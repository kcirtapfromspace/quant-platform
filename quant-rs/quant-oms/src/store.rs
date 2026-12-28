//! SQLite write-through state store for OMS persistence.
//!
//! Mirrors `quant.oms.persistence.SQLiteStateStore`.
//! Uses WAL mode for safe concurrent reads from a single process.
//!
//! Schema:
//!   orders    — one row per order, updated in place on status changes
//!   fills     — append-only fill records
//!   positions — one row per symbol, upserted on every position change

use std::collections::HashMap;
use std::path::Path;

use chrono::{DateTime, NaiveDate, Utc};
use rusqlite::{params, Connection, OpenFlags, OptionalExtension};

use crate::broker::valid_broker_id;
use crate::error::{OmsError, OmsResult};
use crate::models::{Fill, Order, OrderSide, OrderStatus, OrderType, Position, TimeInForce};

/// Metadata key: the first day in New York that the daily program was there to trade.
pub const PROGRAM_SINCE: &str = "program_since";

const SCHEMA_SQL: &str = "
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS orders (
    id              TEXT PRIMARY KEY,
    symbol          TEXT NOT NULL,
    side            TEXT NOT NULL,
    quantity        REAL NOT NULL,
    order_type      TEXT NOT NULL,
    limit_price     REAL,
    stop_price      REAL,
    time_in_force   TEXT NOT NULL,
    broker_order_id TEXT,
    status          TEXT NOT NULL,
    filled_quantity REAL NOT NULL DEFAULT 0.0,
    avg_fill_price  REAL NOT NULL DEFAULT 0.0,
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    strategy_id     TEXT,
    sector          TEXT
);

-- Multiple pending orders may have no broker ID. Once assigned, a broker
-- ID belongs to a single client order, even after settlement and restart.
CREATE UNIQUE INDEX IF NOT EXISTS orders_broker_identity
    ON orders(broker_order_id) WHERE broker_order_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS fills (
    fill_id          TEXT PRIMARY KEY,
    order_id         TEXT NOT NULL,
    broker_order_id  TEXT NOT NULL,
    symbol           TEXT NOT NULL,
    side             TEXT NOT NULL,
    quantity         REAL NOT NULL,
    price            REAL NOT NULL,
    filled_at        TEXT NOT NULL,
    commission       REAL NOT NULL DEFAULT 0.0
);

-- Queue arrival order is stable across a restart. These are not settled fills.
CREATE TABLE IF NOT EXISTS pending_fills (
    sequence         INTEGER PRIMARY KEY,
    fill_id          TEXT NOT NULL UNIQUE,
    order_id         TEXT NOT NULL,
    broker_order_id  TEXT NOT NULL,
    symbol           TEXT NOT NULL,
    side             TEXT NOT NULL,
    quantity         REAL NOT NULL,
    price            REAL NOT NULL,
    filled_at        TEXT NOT NULL,
    commission       REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS positions (
    symbol       TEXT PRIMARY KEY,
    quantity     REAL NOT NULL DEFAULT 0.0,
    avg_cost     REAL NOT NULL DEFAULT 0.0,
    market_price REAL NOT NULL DEFAULT 0.0
);

-- Key/value store for cycle-level metadata (last_rebalance_at, cash, etc.)
-- Ensures run_status is meaningful even after a zero-trade rebalance cycle.
CREATE TABLE IF NOT EXISTS metadata (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
";

fn dt_to_str(dt: DateTime<Utc>) -> String {
    dt.to_rfc3339()
}

fn invalid_field(column: usize, message: &'static str) -> rusqlite::Error {
    rusqlite::Error::FromSqlConversionFailure(column, rusqlite::types::Type::Text, message.into())
}

fn str_to_dt(s: &str, column: usize) -> rusqlite::Result<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(s)
        .map(|dt| dt.with_timezone(&Utc))
        .map_err(|_| invalid_field(column, "invalid persisted timestamp"))
}

const FILL_COLUMNS: &str = "fill_id, order_id, broker_order_id, symbol, side,
                            quantity, price, filled_at, commission";

fn read_fill(row: &rusqlite::Row<'_>) -> rusqlite::Result<Fill> {
    let side: String = row.get(4)?;
    let filled_at: String = row.get(7)?;
    Ok(Fill {
        fill_id: row.get(0)?,
        order_id: row.get(1)?,
        broker_order_id: row.get(2)?,
        symbol: row.get(3)?,
        side: OrderSide::from_str(&side)
            .ok_or_else(|| invalid_field(4, "invalid persisted side"))?,
        quantity: row.get(5)?,
        price: row.get(6)?,
        filled_at: str_to_dt(&filled_at, 7)?,
        commission: row.get(8)?,
    })
}

/// The same execution ID can be replayed only with the original payload.
pub(crate) fn check_duplicate(original: &Fill, replay: &Fill) -> OmsResult<()> {
    if original.fill_id != replay.fill_id
        || original.order_id != replay.order_id
        || original.broker_order_id != replay.broker_order_id
        || original.symbol != replay.symbol
        || original.side != replay.side
        || original.quantity != replay.quantity
        || original.price != replay.price
        || original.filled_at != replay.filled_at
        || original.commission != replay.commission
    {
        return Err(OmsError::InvalidOrder("conflicting fill ID".into()));
    }
    Ok(())
}

/// A consistent read of the last recorded account and risk check.
pub struct BookSnapshot {
    pub execution_mode: Option<&'static str>,
    pub positions: HashMap<String, Position>,
    pub cash: Option<f64>,
    pub risk: HashMap<String, String>,
}

/// Per-order valuation dates are distinct from recorded wall-clock times.
pub struct OrderSnapshot {
    pub orders: Vec<Order>,
    pub fills: Vec<Fill>,
    pub execution_mode: Option<&'static str>,
    pub simulation_sessions: HashMap<String, NaiveDate>,
}

pub struct SqliteStateStore {
    conn: Connection,
}

fn open_unchanging(path: &Path) -> OmsResult<Connection> {
    let mut uri = String::from("file:");
    for byte in path.to_string_lossy().bytes() {
        match byte {
            b'%' | b'?' | b'#' => uri.push_str(&format!("%{byte:02X}")),
            _ if byte.is_ascii() => uri.push(byte.into()),
            _ => uri.push_str(&format!("%{byte:02X}")),
        }
    }
    uri.push_str("?immutable=1");
    let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_URI;
    Ok(Connection::open_with_flags(uri, flags)?)
}

impl SqliteStateStore {
    /// Open (or create) the store at `db_path`.  Use `":memory:"` for tests.
    pub fn new(db_path: impl AsRef<Path>) -> OmsResult<Self> {
        let conn = Connection::open(db_path)?;
        let store = Self { conn };
        store.ensure_schema()?;
        Ok(store)
    }

    /// Never create a database, migrate tables or change journal mode on a read path.
    /// Open the books without a way to change them, also in a folder that cannot be written to.
    ///
    /// The last writer to close removes the files next to the database. A reader needs them, and
    /// cannot create them in such a folder. Then nothing is missing from the database itself, so
    /// it is read as a file that does not change. A program that stopped at a loss limit has
    /// closed its books this way, and that is when they matter most.
    pub fn open_read_only(db_path: impl AsRef<Path>) -> OmsResult<Self> {
        let path = db_path.as_ref();
        let conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        // Opening alone does not read the file yet.
        let readable = conn.query_row("SELECT count(*) FROM sqlite_master", [], |_| Ok(()));
        let mut log = path.as_os_str().to_owned();
        log.push("-wal");
        let conn = match readable {
            Ok(()) => conn,
            Err(_) if !Path::new(&log).exists() => open_unchanging(path)?,
            Err(error) => return Err(error.into()),
        };
        Ok(Self { conn })
    }

    fn ensure_schema(&self) -> OmsResult<()> {
        self.conn.execute_batch(SCHEMA_SQL)?;
        Ok(())
    }

    pub(crate) fn transaction<T>(&self, operation: impl FnOnce() -> OmsResult<T>) -> OmsResult<T> {
        let tx = self.conn.unchecked_transaction()?;
        let result = operation()?;
        tx.commit()?;
        Ok(result)
    }

    // ── Order persistence ─────────────────────────────────────────────────

    pub fn save_order(&self, order: &Order) -> OmsResult<()> {
        if order
            .broker_order_id
            .as_deref()
            .is_some_and(|id| !valid_broker_id(id))
        {
            return Err(OmsError::InvalidOrder("invalid broker order ID".into()));
        }
        // REPLACE would delete an existing owner on a broker-ID conflict.
        // Only update by client ID, and never erase or reassign an existing ID.
        // A pending queue must be promoted inside the matching acknowledgement.
        let changed = self.conn.execute(
            "INSERT INTO orders
             (id, symbol, side, quantity, order_type, limit_price, stop_price,
              time_in_force, broker_order_id, status, filled_quantity,
              avg_fill_price, created_at, updated_at, strategy_id, sector)
             SELECT ?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16
             WHERE NOT EXISTS (
               SELECT 1 FROM pending_fills WHERE order_id=?1 OR broker_order_id=?9
             )
             ON CONFLICT(id) DO UPDATE SET
               symbol=?2, side=?3, quantity=?4, order_type=?5, limit_price=?6,
               stop_price=?7, time_in_force=?8, broker_order_id=?9, status=?10,
               filled_quantity=?11, avg_fill_price=?12, created_at=?13,
               updated_at=?14, strategy_id=?15, sector=?16
             WHERE orders.broker_order_id IS NULL OR orders.broker_order_id=?9",
            params![
                order.id,
                order.symbol,
                order.side.as_str(),
                order.quantity,
                order.order_type.as_str(),
                order.limit_price,
                order.stop_price,
                order.time_in_force.as_str(),
                order.broker_order_id,
                order.status.as_str(),
                order.filled_quantity,
                order.avg_fill_price,
                dt_to_str(order.created_at),
                dt_to_str(order.updated_at),
                order.strategy_id,
                order.sector,
            ],
        )?;
        if changed != 1 {
            return Err(OmsError::InvalidOrder(
                "cannot change a broker order ID".into(),
            ));
        }
        Ok(())
    }

    pub fn load_orders(&self) -> OmsResult<Vec<Order>> {
        self.load_orders_with_ids().map(|(orders, _)| orders)
    }

    /// Build both views from one SELECT. A read-only ledger may predate the
    /// unique index and must never resolve duplicate IDs by last-row-wins.
    pub(crate) fn load_orders_with_ids(&self) -> OmsResult<(Vec<Order>, HashMap<String, String>)> {
        let mut stmt = self.conn.prepare(
            "SELECT id, symbol, side, quantity, order_type, limit_price, stop_price,
                    time_in_force, broker_order_id, status, filled_quantity,
                    avg_fill_price, created_at, updated_at, strategy_id, sector
             FROM orders",
        )?;

        let orders = stmt
            .query_map([], |row| {
                let side_str: String = row.get(2)?;
                let type_str: String = row.get(4)?;
                let tif_str: String = row.get(7)?;
                let status_str: String = row.get(9)?;
                let created_str: String = row.get(12)?;
                let updated_str: String = row.get(13)?;

                Ok(Order {
                    id: row.get(0)?,
                    symbol: row.get(1)?,
                    side: OrderSide::from_str(&side_str)
                        .ok_or_else(|| invalid_field(2, "invalid persisted side"))?,
                    quantity: row.get(3)?,
                    order_type: OrderType::from_str(&type_str)
                        .ok_or_else(|| invalid_field(4, "invalid persisted type"))?,
                    limit_price: row.get(5)?,
                    stop_price: row.get(6)?,
                    time_in_force: TimeInForce::from_str(&tif_str)
                        .ok_or_else(|| invalid_field(7, "invalid persisted tif"))?,
                    broker_order_id: row.get(8)?,
                    status: OrderStatus::from_str(&status_str)
                        .ok_or_else(|| invalid_field(9, "invalid persisted status"))?,
                    filled_quantity: row.get(10)?,
                    avg_fill_price: row.get(11)?,
                    created_at: str_to_dt(&created_str, 12)?,
                    updated_at: str_to_dt(&updated_str, 13)?,
                    strategy_id: row.get(14)?,
                    sector: row.get(15)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let mut ids = HashMap::new();
        for order in &orders {
            if let Some(id) = &order.broker_order_id {
                if !valid_broker_id(id) || ids.insert(id.clone(), order.id.clone()).is_some() {
                    return Err(OmsError::Parse(
                        "invalid or duplicate persisted broker order ID".into(),
                    ));
                }
            }
        }
        Ok((orders, ids))
    }

    // ── Fill persistence ──────────────────────────────────────────────────

    pub fn save_fill(&self, fill: &Fill) -> OmsResult<()> {
        self.insert_fill(fill, false).map(|_| ())
    }

    fn insert_fill(&self, fill: &Fill, pending: bool) -> OmsResult<bool> {
        let (table, other) = if pending {
            ("pending_fills", "fills")
        } else {
            ("fills", "pending_fills")
        };
        let inserted = self.conn.execute(
            &format!(
                "INSERT INTO {table} ({FILL_COLUMNS})
             SELECT ?1,?2,?3,?4,?5,?6,?7,?8,?9
             WHERE NOT EXISTS (SELECT 1 FROM {other} WHERE fill_id=?1)
             ON CONFLICT(fill_id) DO NOTHING"
            ),
            params![
                fill.fill_id,
                fill.order_id,
                fill.broker_order_id,
                fill.symbol,
                fill.side.as_str(),
                fill.quantity,
                fill.price,
                dt_to_str(fill.filled_at),
                fill.commission,
            ],
        )?;
        if inserted == 0 && !pending {
            let existing = self
                .load_fill(&fill.fill_id)?
                .ok_or_else(|| OmsError::InvalidOrder("fill was not recorded".into()))?;
            check_duplicate(&existing, fill)?;
        }
        Ok(inserted == 1)
    }

    pub(crate) fn load_fill(&self, id: &str) -> OmsResult<Option<Fill>> {
        Ok(self
            .conn
            .query_row(
                &format!("SELECT {FILL_COLUMNS} FROM fills WHERE fill_id=?1"),
                [id],
                read_fill,
            )
            .optional()?)
    }

    pub fn load_fills(&self) -> OmsResult<Vec<Fill>> {
        let mut stmt = self
            .conn
            .prepare(&format!("SELECT {FILL_COLUMNS} FROM fills"))?;
        let fills = stmt
            .query_map([], read_fill)?
            .collect::<rusqlite::Result<_>>()?;

        Ok(fills)
    }

    /// Old read-only ledgers have no early-fill queue. Never migrate on read.
    pub(crate) fn load_pending(
        &self,
        owner: Option<&str>,
        broker: Option<&str>,
    ) -> OmsResult<Vec<Fill>> {
        let exists: bool = self.conn.query_row(
            "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name='pending_fills')",
            [], |row| row.get(0),
        )?;
        if !exists {
            return Ok(Vec::new());
        }
        let mut stmt = self.conn.prepare(&format!(
            "SELECT {FILL_COLUMNS},
               EXISTS(SELECT 1 FROM fills WHERE fill_id=pending_fills.fill_id)
             FROM pending_fills
             WHERE ?1 IS NULL OR order_id=?1 OR broker_order_id=?2 ORDER BY sequence"
        ))?;
        let mut rows = stmt.query(params![owner, broker])?;
        let mut queue = Vec::new();
        while let Some(row) = rows.next()? {
            if row.get::<_, bool>(9)? {
                return Err(OmsError::Parse("fill is both pending and committed".into()));
            }
            queue.push(read_fill(row)?);
        }
        Ok(queue)
    }

    /// Check the exact order, holdings and queue used to stage this transition.
    /// The caller holds one SQLite transaction from comparison through commit.
    pub(crate) fn check_snapshot(
        &self,
        prior: &Order,
        held: Option<&Position>,
        broker_id: Option<&str>,
        expected: &[Fill],
    ) -> OmsResult<()> {
        let current: bool = self.conn.query_row(
            "SELECT EXISTS (
               SELECT 1 FROM orders o LEFT JOIN positions p ON o.symbol=p.symbol
               WHERE o.id=?1 AND o.symbol=?2 AND o.side=?3 AND o.quantity=?4
                 AND o.status=?5 AND o.broker_order_id IS ?6
                 AND o.filled_quantity=?7 AND o.avg_fill_price=?8
                 AND p.quantity IS ?9 AND p.avg_cost IS ?10
                 AND o.order_type=?11 AND o.limit_price IS ?12
                 AND NOT EXISTS (SELECT 1 FROM orders WHERE broker_order_id=?13 AND id<>?1)
             )",
            params![
                prior.id,
                prior.symbol,
                prior.side.as_str(),
                prior.quantity,
                prior.status.as_str(),
                prior.broker_order_id,
                prior.filled_quantity,
                prior.avg_fill_price,
                held.map(|p| p.quantity),
                held.map(|p| p.avg_cost),
                prior.order_type.as_str(),
                prior.limit_price,
                broker_id,
            ],
            |row| row.get(0),
        )?;
        let pending = self.load_pending(Some(&prior.id), broker_id)?;
        if !current || pending.len() != expected.len() {
            return Err(OmsError::InvalidOrder(
                "stale order or queue, reload ledger".into(),
            ));
        }
        for (stored, original) in pending.iter().zip(expected) {
            check_duplicate(stored, original)?;
        }
        Ok(())
    }

    pub(crate) fn stage_early_fill(
        &self,
        order: &Order,
        held: Option<&Position>,
        queue: &[Fill],
        fill: &Fill,
    ) -> OmsResult<()> {
        self.transaction(|| {
            self.check_snapshot(order, held, Some(&fill.broker_order_id), queue)?;
            if !self.insert_fill(fill, true)? {
                return Err(OmsError::InvalidOrder(
                    "fill ID already reserved, reload ledger".into(),
                ));
            }
            Ok(())
        })
    }

    /// Called inside the transaction after checking the exact queue snapshot.
    /// A terminal broker observation can also serve as an acknowledgement.
    pub(crate) fn record_executions(
        &self,
        order: &Order,
        fills: &[Fill],
        promote: bool,
    ) -> OmsResult<()> {
        if promote {
            let removed = self.conn.execute(
                "DELETE FROM pending_fills WHERE order_id=?1 AND broker_order_id=?2",
                params![order.id, order.broker_order_id],
            )?;
            if removed != fills.len() {
                return Err(OmsError::InvalidOrder("incomplete early fill queue".into()));
            }
        }
        for fill in fills {
            if !self.insert_fill(fill, false)? {
                return Err(OmsError::InvalidOrder(
                    "fill already recorded, reload ledger".into(),
                ));
            }
        }
        Ok(())
    }

    /// Commit an acknowledgement, cancellation or fill batch. No callback
    /// writes account cash. Only an acknowledgement can consume a queue.
    pub(crate) fn save_transition(
        &self,
        prior: &Order,
        held: Option<&Position>,
        order: &Order,
        fills: &[Fill],
        position: Option<(&mut Position, f64)>,
    ) -> OmsResult<()> {
        self.transaction(|| {
            let promote = prior.status == OrderStatus::Pending && !fills.is_empty();
            let expected = if promote { fills } else { &[] };
            self.check_snapshot(prior, held, order.broker_order_id.as_deref(), expected)?;
            self.record_executions(order, fills, promote)?;
            self.save_order(order)?;
            if let Some((position, prior_mark)) = position {
                // Publish a local quote only if no other writer changed its base.
                position.market_price = self.conn.query_row(
                    "INSERT INTO positions (symbol, quantity, avg_cost, market_price)
                     VALUES (?1,?2,?3,?4)
                     ON CONFLICT(symbol) DO UPDATE SET quantity=?2, avg_cost=?3,
                     market_price=CASE WHEN positions.market_price=?5 THEN ?4
                                       ELSE positions.market_price END
                     RETURNING market_price",
                    params![
                        position.symbol,
                        position.quantity,
                        position.avg_cost,
                        position.market_price,
                        prior_mark
                    ],
                    |row| row.get(0),
                )?;
            }
            Ok(())
        })
    }

    // ── Position persistence ──────────────────────────────────────────────

    pub fn save_position(&self, position: &Position) -> OmsResult<()> {
        let changed = self.conn.execute(
            "INSERT OR REPLACE INTO positions (symbol, quantity, avg_cost, market_price)
             VALUES (?1, ?2, ?3, ?4)",
            params![
                position.symbol,
                position.quantity,
                position.avg_cost,
                position.market_price,
            ],
        )?;
        if changed != 1 {
            return Err(OmsError::InvalidOrder("position was not recorded".into()));
        }
        Ok(())
    }

    pub fn load_positions(&self) -> OmsResult<HashMap<String, Position>> {
        let mut stmt = self
            .conn
            .prepare("SELECT symbol, quantity, avg_cost, market_price FROM positions")?;

        let positions = stmt
            .query_map([], |row| {
                Ok(Position {
                    symbol: row.get(0)?,
                    quantity: row.get(1)?,
                    avg_cost: row.get(2)?,
                    market_price: row.get(3)?,
                })
            })?
            .map(|row| row.map(|p| (p.symbol.clone(), p)))
            .collect::<rusqlite::Result<_>>()?;

        Ok(positions)
    }

    // ── Broker-ID map ─────────────────────────────────────────────────────

    pub fn load_broker_id_map(&self) -> OmsResult<HashMap<String, String>> {
        self.load_orders_with_ids().map(|(_, ids)| ids)
    }

    /// Returns the OMS order ID for an unambiguous broker order ID, if it exists.
    pub fn find_order_id_by_broker_id(&self, broker_order_id: &str) -> OmsResult<Option<String>> {
        if !valid_broker_id(broker_order_id) {
            return Err(OmsError::InvalidOrder("invalid broker order ID".into()));
        }
        let mut stmt = self
            .conn
            .prepare("SELECT id FROM orders WHERE broker_order_id=?1 LIMIT 2")?;
        let mut matches = stmt.query_map([broker_order_id], |row| row.get(0))?;
        let first = matches.next().transpose()?;
        if matches.next().transpose()?.is_some() {
            return Err(OmsError::Parse(
                "duplicate persisted broker order ID".into(),
            ));
        }
        Ok(first)
    }

    // ── Metadata persistence ──────────────────────────────────────────────

    pub fn save_metadata(&self, key: &str, value: &str) -> OmsResult<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO metadata (key, value) VALUES (?1, ?2)",
            params![key, value],
        )?;
        Ok(())
    }

    pub fn load_metadata(&self, key: &str) -> OmsResult<Option<String>> {
        let result = self
            .conn
            .query_row(
                "SELECT value FROM metadata WHERE key = ?1",
                params![key],
                |row| row.get::<_, String>(0),
            )
            .optional()?;
        Ok(result)
    }

    /// Never expose the ledger's broker account identifier to a dashboard.
    fn execution_mode(&self) -> OmsResult<Option<&'static str>> {
        Ok(match self.load_metadata("execution_account")?.as_deref() {
            Some("local") => Some("simulation"),
            Some(v) if v.strip_prefix("paper:").is_some_and(|id| !id.is_empty()) => Some("paper"),
            _ => None,
        })
    }

    /// Match cumulative order quantities to individual executions from the
    /// same SQLite snapshot, even if a writer commits during the read.
    pub fn load_order_snapshot(&self) -> OmsResult<OrderSnapshot> {
        let tx = self.conn.unchecked_transaction()?;
        let orders = self.load_orders()?;
        let fills = self.load_fills()?;
        let execution_mode = self.execution_mode()?;
        let mut simulation_sessions = HashMap::new();
        if execution_mode == Some("simulation") {
            let mut stmt = self
                .conn
                .prepare("SELECT key,value FROM metadata WHERE key GLOB 'simulation_session:*'")?;
            let rows = stmt.query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
            })?;
            for pair in rows {
                let (key, date) = pair?;
                if let Some(id) = key.strip_prefix("simulation_session:") {
                    let session = date
                        .parse()
                        .map_err(|_| OmsError::Parse("invalid simulation session".into()))?;
                    simulation_sessions.insert(id.to_string(), session);
                }
            }
        }
        tx.commit()?;
        Ok(OrderSnapshot {
            orders,
            fills,
            execution_mode,
            simulation_sessions,
        })
    }

    /// Prevent a concurrent writer from changing cash between the position
    /// and risk reads. No migrations or writes are needed by a dashboard.
    pub fn load_book_snapshot(&self) -> OmsResult<BookSnapshot> {
        let tx = self.conn.unchecked_transaction()?;
        let positions = self.load_positions()?;
        let cash = self
            .load_metadata("cash")?
            .map(|raw| {
                raw.parse::<f64>()
                    .ok()
                    .filter(|n| n.is_finite())
                    .ok_or_else(|| {
                        crate::error::OmsError::Parse("non-finite or invalid cash balance".into())
                    })
            })
            .transpose()?;
        let risk = self.load_risk_metadata()?;
        let execution_mode = self.execution_mode()?;
        tx.commit()?;
        Ok(BookSnapshot {
            execution_mode,
            positions,
            cash,
            risk,
        })
    }

    /// A single SELECT gives dashboard readers a consistent risk snapshot.
    pub fn load_risk_metadata(&self) -> OmsResult<HashMap<String, String>> {
        let mut stmt = self
            .conn
            .prepare("SELECT key, value FROM metadata WHERE key GLOB 'risk_*'")?;
        let values = stmt
            .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?;
        Ok(values)
    }

    pub fn save_metadata_batch(&self, entries: &[(&str, String)]) -> OmsResult<()> {
        let tx = self.conn.unchecked_transaction()?;
        for (key, value) in entries {
            self.save_metadata(key, value)?;
        }
        tx.commit()?;
        Ok(())
    }

    /// Claim an exchange session before the first side effect. This marker is
    /// separate from last_rebalance_at: a crash must not authorize another POST.
    pub fn claim_session(&self, date: NaiveDate) -> OmsResult<bool> {
        let claimed = self.conn.execute(
            "INSERT INTO metadata (key,value) VALUES ('execution_session',?1)
             ON CONFLICT(key) DO UPDATE SET value=excluded.value
             WHERE metadata.value < excluded.value",
            [date.to_string()],
        )?;
        Ok(claimed == 1)
    }

    /// Apply a reconciled or simulated snapshot as one unit. The caller must
    /// include flat positions too, so a previously held balance can reach zero.
    pub fn save_book(
        &self,
        orders: &[Order],
        fills: &[Fill],
        positions: &HashMap<String, Position>,
        cash: f64,
    ) -> OmsResult<()> {
        self.save_book_with_metadata(orders, fills, positions, cash, &[], None)
    }

    /// Store the session that supplied the simulated fill price alongside
    /// the actual time of the run. Leave legacy records explicitly undated.
    pub fn save_simulation(
        &self,
        orders: &[Order],
        fills: &[Fill],
        positions: &HashMap<String, Position>,
        cash: f64,
        session: NaiveDate,
        risk: &[(&str, String)],
    ) -> OmsResult<()> {
        let keys: Vec<_> = orders
            .iter()
            .map(|o| format!("simulation_session:{}", o.id))
            .collect();
        let mut entries = risk.to_vec();
        entries.push(("last_rebalance_at", session.to_string()));
        entries.extend(keys.iter().map(|k| (k.as_str(), session.to_string())));
        self.save_book_with_metadata(orders, fills, positions, cash, &entries, Some(session))
    }

    /// One transaction also publishes the risk state and completion marker
    /// associated with the settled local book. Never expose fills with stale NAV.
    fn save_book_with_metadata(
        &self,
        orders: &[Order],
        fills: &[Fill],
        positions: &HashMap<String, Position>,
        cash: f64,
        entries: &[(&str, String)],
        simulation: Option<NaiveDate>,
    ) -> OmsResult<()> {
        let tx = self.conn.unchecked_transaction()?;
        if let Some(date) = simulation {
            if !self.claim_session(date)? {
                return Err(OmsError::InvalidOrder(
                    "session already claimed, refusing to replay an order batch".into(),
                ));
            }
        }
        for (key, value) in entries {
            self.save_metadata(key, value)?;
        }
        self.write_book_rows(orders, fills, positions, cash)?;
        tx.commit()?;
        Ok(())
    }

    /// The caller owns the SQLite transaction and its session or account marker.
    pub(crate) fn write_book_rows(
        &self,
        orders: &[Order],
        fills: &[Fill],
        positions: &HashMap<String, Position>,
        cash: f64,
    ) -> OmsResult<()> {
        for order in orders {
            self.save_order(order)?;
        }
        for fill in fills {
            self.save_fill(fill)?;
        }
        for position in positions.values() {
            self.save_position(position)?;
        }
        self.save_metadata("cash", &cash.to_string())
    }

    /// Date of the last completed rebalance cycle, or `None`.
    /// Reads from the `metadata` table (set on every cycle, even zero-trade).
    /// Falls back to `last_order_date()` for stores predating this migration.
    pub fn last_rebalance_date(&self) -> OmsResult<Option<NaiveDate>> {
        if let Some(s) = self.load_metadata("last_rebalance_at")? {
            let d = NaiveDate::parse_from_str(&s, "%Y-%m-%d")
                .map_err(|e| crate::error::OmsError::Parse(e.to_string()))?;
            return Ok(Some(d));
        }
        self.last_order_date()
    }

    /// Returns the date (in local time) of the most recently created order,
    /// or `None` if no orders exist in the store.
    pub fn last_order_date(&self) -> OmsResult<Option<NaiveDate>> {
        let result = self
            .conn
            .query_row(
                "SELECT created_at FROM orders ORDER BY created_at DESC LIMIT 1",
                [],
                |row| row.get::<_, String>(0),
            )
            .optional()?;

        Ok(result
            .as_deref()
            .map(|dt| str_to_dt(dt, 0))
            .transpose()?
            .map(|dt| dt.with_timezone(&chrono::Local).date_naive()))
    }
}

// ── Unit tests ────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{Order, OrderSide, OrderType};

    fn in_memory_store() -> SqliteStateStore {
        SqliteStateStore::new(":memory:").unwrap()
    }

    #[test]
    fn test_save_and_load_order() {
        let store = in_memory_store();
        let order = Order::new("AAPL", OrderSide::Buy, 10.0, OrderType::Market);
        let id = order.id.clone();
        store.save_order(&order).unwrap();

        let loaded = store.load_orders().unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].id, id);
        assert_eq!(loaded[0].symbol, "AAPL");
    }

    #[test]
    fn test_save_and_load_position() {
        let store = in_memory_store();
        let mut pos = Position::new("MSFT");
        pos.quantity = 5.0;
        pos.avg_cost = 300.0;
        pos.market_price = 310.0;
        store.save_position(&pos).unwrap();

        let loaded = store.load_positions().unwrap();
        assert_eq!(loaded.len(), 1);
        let loaded_pos = &loaded["MSFT"];
        assert!((loaded_pos.quantity - 5.0).abs() < 1e-12);
        assert!((loaded_pos.avg_cost - 300.0).abs() < 1e-12);
    }

    #[test]
    fn test_save_and_load_fill() {
        let store = in_memory_store();
        let fill = Fill {
            fill_id: "f1".into(),
            order_id: "o1".into(),
            broker_order_id: "b1".into(),
            symbol: "AAPL".into(),
            side: OrderSide::Buy,
            quantity: 10.0,
            price: 150.0,
            filled_at: Utc::now(),
            commission: 1.0,
        };
        store.save_fill(&fill).unwrap();

        let loaded = store.load_fills().unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].fill_id, "f1");
    }

    #[test]
    fn readonly_order_snapshot_releases_transaction_after_bad_fill() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let writer = SqliteStateStore::new(file.path()).unwrap();
        let reader = SqliteStateStore::open_read_only(file.path()).unwrap();
        let order = Order::new("AAPL", OrderSide::Buy, 1., OrderType::Market);
        writer.save_order(&order).unwrap();
        writer
            .conn
            .execute(
                "INSERT INTO fills VALUES ('f1',?1,'b1','AAPL','buy',1,50,'bad time',0)",
                [&order.id],
            )
            .unwrap();
        assert!(reader.load_order_snapshot().is_err());
        writer.conn.execute("DELETE FROM fills", []).unwrap();
        let snapshot = reader.load_order_snapshot().unwrap();
        assert_eq!(snapshot.orders[0].id, order.id);
        assert!(snapshot.fills.is_empty());
        assert!(snapshot.execution_mode.is_none());
        assert!(snapshot.simulation_sessions.is_empty());
        assert!(reader.save_order(&order).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn books_stay_readable_in_a_locked_folder_after_the_writer_has_left() {
        use std::{fs, os::unix::fs::PermissionsExt};
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("ledger.db");
        let lock = |mode| {
            fs::set_permissions(folder.path(), fs::Permissions::from_mode(mode)).unwrap();
        };
        let halt = || {
            let reader = SqliteStateStore::open_read_only(&path)?;
            reader.load_metadata("risk_halted")
        };
        let writer = SqliteStateStore::new(&path).unwrap();
        writer.save_metadata("risk_halted", "none").unwrap();
        lock(0o555);
        assert_eq!(halt().unwrap().as_deref(), Some("none"));
        lock(0o755);
        writer.save_metadata("risk_halted", "drawdown").unwrap();
        drop(writer);
        lock(0o555);
        let after = halt();
        // The next writer is seen again.
        lock(0o755);
        let writer = SqliteStateStore::new(&path).unwrap();
        writer.save_metadata("risk_halted", "daily").unwrap();
        lock(0o555);
        let next = halt();
        lock(0o755);
        assert_eq!(after.unwrap().as_deref(), Some("drawdown"));
        assert_eq!(next.unwrap().as_deref(), Some("daily"));
        assert!(SqliteStateStore::open_read_only(folder.path().join("none.db")).is_err());
    }

    #[test]
    fn test_order_overwrite_on_replace() {
        let store = in_memory_store();
        let mut order = Order::new("AAPL", OrderSide::Buy, 10.0, OrderType::Market);
        store.save_order(&order).unwrap();
        order.status = OrderStatus::Filled;
        order.filled_quantity = 10.0;
        store.save_order(&order).unwrap();

        let loaded = store.load_orders().unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].status, OrderStatus::Filled);
    }

    #[test]
    fn conflicting_broker_id_rolls_back_the_entire_book_without_replacing_either_owner() {
        let store = in_memory_store();
        let mut a = Order::new("AAA", OrderSide::Buy, 2., OrderType::Market);
        a.status = OrderStatus::Submitted;
        a.broker_order_id = Some("one".into());
        let mut b = Order::new("BBB", OrderSide::Buy, 2., OrderType::Market);
        store
            .save_book(&[a.clone(), b.clone()], &[], &HashMap::new(), 100.)
            .unwrap();
        a.status = OrderStatus::Cancelled;
        b.status = OrderStatus::Submitted;
        b.broker_order_id = Some("one".into());
        assert!(store
            .save_book(&[a.clone(), b.clone()], &[], &HashMap::new(), 50.)
            .is_err());
        for remap in [None, Some("other".into())] {
            a.broker_order_id = remap;
            assert!(store.save_order(&a).is_err());
        }
        let orders = store.load_orders().unwrap();
        assert_eq!(orders.len(), 2);
        assert!(orders
            .iter()
            .any(|o| o.id == a.id && o.status == OrderStatus::Submitted));
        assert!(orders
            .iter()
            .any(|o| o.id == b.id && o.status == OrderStatus::Pending));
        assert_eq!(store.find_order_id_by_broker_id("one").unwrap(), Some(a.id));
        assert_eq!(store.load_metadata("cash").unwrap().as_deref(), Some("100"));
    }

    #[test]
    fn legacy_ambiguous_ids_never_resolve_to_an_arbitrary_owner() {
        let file = tempfile::NamedTempFile::new().unwrap();
        let store = SqliteStateStore::new(file.path()).unwrap();
        for symbol in ["AAA", "BBB"] {
            store
                .save_order(&Order::new(symbol, OrderSide::Buy, 2., OrderType::Market))
                .unwrap();
        }
        store
            .conn
            .execute_batch(
                "DROP INDEX orders_broker_identity;
            UPDATE orders SET broker_order_id='duplicate', status='submitted';",
            )
            .unwrap();
        let reader = SqliteStateStore::open_read_only(file.path()).unwrap();
        assert!(reader.load_orders().is_err());
        assert!(reader.load_broker_id_map().is_err());
        assert!(reader.find_order_id_by_broker_id("duplicate").is_err());
        let mut oms = crate::OrderManagementSystem::new(Some(reader));
        assert!(oms.restore_state().is_err());
        assert!(SqliteStateStore::new(file.path()).is_err());
        // Refusing migration never deletes a conflicting row.
        let n: i64 = store
            .conn
            .query_row("SELECT count(*) FROM orders", [], |row| row.get(0))
            .unwrap();
        assert_eq!(n, 2);
        store
            .conn
            .execute(
                "UPDATE orders SET broker_order_id='  ' WHERE symbol='AAA'",
                [],
            )
            .unwrap();
        assert!(oms.restore_state().is_err());
    }

    #[test]
    fn readonly_never_creates_schema_or_updates_balances() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("book.db");
        assert!(SqliteStateStore::open_read_only(&path).is_err());
        assert!(!path.exists());
        let writer = SqliteStateStore::new(&path).unwrap();
        writer
            .save_metadata_batch(&[
                ("risk_last_nav", "42".into()),
                ("risk_halted", "none".into()),
                ("cash", "12".into()),
            ])
            .unwrap();
        let reader = SqliteStateStore::open_read_only(&path).unwrap();
        assert!(reader.save_metadata("cash", "0").is_err());
        let state = reader.load_risk_metadata().unwrap();
        assert_eq!(state.len(), 2);
        assert_eq!(state["risk_last_nav"], "42");
        assert_eq!(writer.load_metadata("cash").unwrap().as_deref(), Some("12"));
    }

    #[test]
    fn simulation_claim_is_atomic_with_the_final_cash_write() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let store = SqliteStateStore::new(tmp.path()).unwrap();
        let day: NaiveDate = "2026-03-30".parse().unwrap();
        store
            .conn
            .execute_batch(
                "CREATE TEMP TRIGGER reject_cash BEFORE INSERT ON metadata
             WHEN NEW.key='cash' BEGIN SELECT RAISE(ABORT,'cash failure'); END;",
            )
            .unwrap();
        let order = Order::new("AAA", OrderSide::Buy, 1., OrderType::Market);
        assert!(store
            .save_simulation(&[order], &[], &HashMap::new(), 99., day, &[])
            .is_err());
        drop(store);
        let retry = SqliteStateStore::new(tmp.path()).unwrap();
        assert!(retry.load_orders().unwrap().is_empty());
        for key in ["execution_session", "last_rebalance_at", "cash"] {
            assert_eq!(retry.load_metadata(key).unwrap(), None);
        }
        retry
            .save_simulation(&[], &[], &HashMap::new(), 100., day, &[])
            .unwrap();
        assert!(retry
            .save_simulation(&[], &[], &HashMap::new(), 0., day, &[])
            .is_err());
        assert_eq!(retry.load_metadata("cash").unwrap().as_deref(), Some("100"));
        assert_eq!(retry.last_rebalance_date().unwrap(), Some(day));
    }

    #[test]
    fn session_claim_survives_restart_and_rejects_replays() {
        let tmp = tempfile::NamedTempFile::new().unwrap();
        let first = SqliteStateStore::new(tmp.path()).unwrap();
        let day: NaiveDate = "2026-03-30".parse().unwrap();
        assert!(first.claim_session(day).unwrap());
        let second = SqliteStateStore::new(tmp.path()).unwrap();
        assert!(!second.claim_session(day).unwrap());
        assert!(!second.claim_session(day.pred_opt().unwrap()).unwrap());
        assert!(second.claim_session(day.succ_opt().unwrap()).unwrap());
    }

    #[test]
    fn invalid_persisted_rows_do_not_disappear_or_change_side() {
        let store = in_memory_store();
        let order = Order::new("AAPL", OrderSide::Sell, 5., OrderType::Market);
        store.save_order(&order).unwrap();
        store
            .conn
            .execute("UPDATE orders SET side='unknown'", [])
            .unwrap();
        assert!(store.load_orders().is_err());
        store
            .conn
            .execute("INSERT INTO positions VALUES ('AAPL','oops',20,20)", [])
            .unwrap();
        assert!(store.load_positions().is_err());
    }
    #[test]
    fn cash_write_failure_rolls_back_fills_positions_halt_and_completion_together() {
        let store = in_memory_store();
        store.save_metadata("cash", "1000").unwrap();
        store.save_metadata("risk_last_nav", "1000").unwrap();
        let date = NaiveDate::from_ymd_opt(2026, 3, 30).unwrap();
        assert!(store.claim_session(date).unwrap());
        store
            .conn
            .execute_batch(
                "CREATE TRIGGER abort_settlement BEFORE INSERT ON metadata
             WHEN NEW.key='cash' BEGIN SELECT RAISE(ABORT,'injected failure'); END;",
            )
            .unwrap();
        let order = Order::new("AAA", OrderSide::Buy, 1., OrderType::Market);
        let fill = Fill {
            fill_id: "only".into(),
            order_id: order.id.clone(),
            broker_order_id: "sim".into(),
            symbol: "AAA".into(),
            side: OrderSide::Buy,
            quantity: 1.,
            price: 100.,
            filled_at: Utc::now(),
            commission: 1.,
        };
        let mut p = Position::new("AAA");
        p.apply_fill(&fill);
        p.market_price = 100.;
        let err = store
            .save_book_with_metadata(
                &[order],
                &[fill],
                &HashMap::from([("AAA".into(), p)]),
                899.,
                &[
                    ("risk_last_nav", "999".into()),
                    ("risk_halted", "daily".into()),
                    ("last_rebalance_at", date.to_string()),
                ],
                None,
            )
            .unwrap_err();
        assert!(err.to_string().contains("injected failure"));
        assert!(store.load_orders().unwrap().is_empty());
        assert!(store.load_fills().unwrap().is_empty());
        assert!(store.load_positions().unwrap().is_empty());
        assert_eq!(
            store.load_metadata("cash").unwrap().as_deref(),
            Some("1000")
        );
        assert_eq!(
            store.load_metadata("risk_last_nav").unwrap().as_deref(),
            Some("1000")
        );
        assert!(store.load_metadata("risk_halted").unwrap().is_none());
        assert!(store.load_metadata("last_rebalance_at").unwrap().is_none());
        assert!(!store.claim_session(date).unwrap());
    }
}
