//! What a person sets for a position of play money: a stop, and the prices at which to get out with
//! a gain.
//!
//! Both have tables of their own next to the positions, so files from before them stay readable, and
//! an older version of this server can still open a file that has them.

use quant_strategy::hourly::{self, Breakout};

use super::*;

/// The most that a position may lose at its stop when it is opened, as a part of the account.
pub(crate) const MOST_RISK: f64 = 0.05;
/// The market's price and the one that a stop goes by are often 0.2% apart, so a stop that is closer
/// than this would be hit by chance.
const CLOSEST_STOP: f64 = 0.003;

pub(crate) const TABLES: &str = "
CREATE TABLE IF NOT EXISTS aims (
    position TEXT PRIMARY KEY, near REAL NOT NULL, far REAL NOT NULL, action TEXT NOT NULL,
    reached_at INTEGER
);
CREATE TABLE IF NOT EXISTS exits (trade TEXT PRIMARY KEY, reason TEXT NOT NULL);";

pub(super) const STOPS: &str = "
CREATE TABLE IF NOT EXISTS stops (
    position TEXT PRIMARY KEY, entry REAL NOT NULL, distance REAL NOT NULL, price REAL NOT NULL,
    best REAL NOT NULL, trailing INTEGER NOT NULL
);";

// ── The target ────────────────────────────────────────────────────────────────

/// What happens when the price reaches the target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Then {
    /// Nothing is traded. The dashboard says that it is reached.
    Show,
    Half,
    All,
}

impl Then {
    fn name(self) -> &'static str {
        match self {
            Self::Show => "show",
            Self::Half => "half",
            Self::All => "all",
        }
    }

    /// The part of the position that is closed.
    pub(crate) fn part(self) -> f64 {
        match self {
            Self::Show => 0.0,
            Self::Half => 0.5,
            Self::All => 1.0,
        }
    }
}

/// The area that a person sends. The order of the two prices does not matter.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct AimWish {
    pub from: f64,
    pub to: f64,
    pub then: Then,
}

/// Where a person wants to get out with a gain.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Aim {
    /// The edge that the price reaches first.
    pub from: f64,
    pub to: f64,
    pub then: Then,
    /// It acts only once.
    pub reached_at: Option<i64>,
}

impl Aim {
    /// `price` is the one of now.
    pub(crate) fn new(wish: AimWish, side: Side, price: f64) -> Result<Self, ApiError> {
        let AimWish { from, to, then } = wish;
        if ![from, to]
            .iter()
            .all(|edge| edge.is_finite() && *edge > 0.0)
        {
            return Err(refused("A target needs two prices"));
        }
        let long = side == Side::Long;
        let (from, to) = if (from < to) == long {
            (from, to)
        } else {
            (to, from)
        };
        let aim = Self {
            from,
            to,
            then,
            reached_at: None,
        };
        if aim.is_reached(side, price) {
            let (side, place) = if long {
                ("long", "above")
            } else {
                ("short", "below")
            };
            return Err(refused(format!(
                "The target of a {side} has to be {place} the price of ${price:.2}"
            )));
        }
        Ok(aim)
    }

    pub(crate) fn is_reached(&self, side: Side, price: f64) -> bool {
        match side {
            Side::Long => price >= self.from,
            Side::Short => price <= self.from,
        }
    }
}

/// The targets of all positions in a file, by position.
pub(crate) fn aims(file: &Connection) -> rusqlite::Result<HashMap<String, Aim>> {
    let mut query = file.prepare("SELECT position, near, far, action, reached_at FROM aims")?;
    let aims = query.query_map([], |row| {
        let then = match row.get::<_, String>(3)?.as_str() {
            "half" => Then::Half,
            "all" => Then::All,
            _ => Then::Show,
        };
        let aim = Aim {
            from: row.get(1)?,
            to: row.get(2)?,
            then,
            reached_at: row.get(4)?,
        };
        Ok((row.get(0)?, aim))
    })?;
    aims.collect()
}

pub(crate) fn write_aim(
    file: &Connection,
    position: &str,
    aim: Option<Aim>,
) -> rusqlite::Result<()> {
    match aim {
        Some(aim) => file.execute(
            "INSERT OR REPLACE INTO aims VALUES (?1, ?2, ?3, ?4, ?5)",
            params![position, aim.from, aim.to, aim.then.name(), aim.reached_at],
        ),
        None => file.execute("DELETE FROM aims WHERE position = ?1", [position]),
    }?;
    Ok(())
}

/// It does not act again after this.
pub(crate) fn note_reached(file: &Connection, position: &str, at: i64) -> rusqlite::Result<()> {
    file.execute(
        "UPDATE aims SET reached_at = ?2 WHERE position = ?1",
        params![position, at],
    )?;
    Ok(())
}

// ── The stop ──────────────────────────────────────────────────────────────────

/// Fails when a stop cannot be at this price. It has to be behind all of `prices`. The first of them
/// is the one that it goes by.
pub(crate) fn check_stop(side: Side, stop: f64, prices: [f64; 2]) -> Result<(), ApiError> {
    if !(stop.is_finite() && stop > 0.0) {
        return Err(refused("A position needs a stop"));
    }
    let long = side == Side::Long;
    let is_behind = |price: f64| if long { stop < price } else { stop > price };
    if !prices.into_iter().all(is_behind) {
        let (side, place) = if long {
            ("long", "below")
        } else {
            ("short", "above")
        };
        return Err(refused(format!(
            "The stop of a {side} has to be {place} the price of ${:.2}",
            prices[0]
        )));
    }
    if (stop / prices[0] - 1.0).abs() < CLOSEST_STOP {
        let closest = CLOSEST_STOP * 100.0;
        return Err(refused(format!(
            "A stop closer than {closest}% would be hit by chance"
        )));
    }
    Ok(())
}

/// A stop at GMX's prices, and whether it follows the price.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Guard {
    pub stop: hourly::Stop,
    pub trailing: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
pub struct StopWish {
    pub stop: f64,
    #[serde(default)]
    pub trailing: bool,
}

impl Guard {
    /// How far it follows depends on how far it is from `price`: that of the entry, or of the moment
    /// in which it is set.
    pub fn new(wish: StopWish, side: Side, price: f64) -> Self {
        let breakout = Breakout {
            long: side == Side::Long,
            day: ((price - wish.stop) / price).abs(),
        };
        Self {
            stop: hourly::Stop {
                price: wish.stop,
                ..hourly::Stop::new(breakout, price)
            },
            trailing: wish.trailing,
        }
    }
}

/// The stops of all positions in a file, by position.
pub(super) fn stops(book: &Book) -> rusqlite::Result<HashMap<String, Guard>> {
    let side = |id: &str| (book.positions.iter()).find_map(|p| (p.id == id).then(|| p.long()));
    let mut query = (book.file)
        .prepare("SELECT position, entry, distance, price, best, trailing FROM stops")?;
    let stops = query.query_map([], |row| {
        let id: String = row.get(0)?;
        let breakout = Breakout {
            long: side(&id).unwrap_or(true),
            day: row.get(2)?,
        };
        let stop = hourly::Stop {
            breakout,
            entry: row.get(1)?,
            price: row.get(3)?,
            best: row.get(4)?,
        };
        let trailing = row.get(5)?;
        Ok((id, Guard { stop, trailing }))
    })?;
    stops.collect()
}

pub(super) fn write_stop(file: &Connection, position: &str, guard: Guard) -> rusqlite::Result<()> {
    let Guard { stop, trailing } = guard;
    file.execute(
        "INSERT OR REPLACE INTO stops VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
        params![
            position,
            stop.entry,
            stop.breakout.day,
            stop.price,
            stop.best,
            trailing
        ],
    )?;
    Ok(())
}

// ── Why a position was closed ─────────────────────────────────────────────────

/// Writes down a reason that the table of the trades has no place for.
pub(crate) fn write_exit(file: &Connection, trade: &str, reason: &str) -> rusqlite::Result<()> {
    file.execute("INSERT INTO exits VALUES (?1, ?2)", params![trade, reason])?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wish(from: f64, to: f64) -> AimWish {
        AimWish {
            from,
            to,
            then: Then::Half,
        }
    }

    #[test]
    fn a_target_begins_at_the_edge_that_the_price_reaches_first() {
        for (from, to) in [(110.0, 120.0), (120.0, 110.0)] {
            let aim = Aim::new(wish(from, to), Side::Long, 100.0).unwrap();
            assert_eq!((aim.from, aim.to), (110.0, 120.0));
            assert!(!aim.is_reached(Side::Long, 109.9) && aim.is_reached(Side::Long, 110.0));
        }
        let aim = Aim::new(wish(80.0, 90.0), Side::Short, 100.0).unwrap();
        assert_eq!((aim.from, aim.to), (90.0, 80.0));
        assert!(!aim.is_reached(Side::Short, 90.1) && aim.is_reached(Side::Short, 90.0));
    }

    #[test]
    fn a_target_is_on_the_winning_side() {
        // Also when only a part of the area is on the other side.
        for (side, from, to) in [
            (Side::Long, 90.0, 95.0),
            (Side::Long, 95.0, 110.0),
            (Side::Long, 100.0, 110.0),
            (Side::Short, 90.0, 110.0),
            (Side::Long, f64::NAN, 110.0),
            (Side::Short, 0.0, 90.0),
        ] {
            let refused = Aim::new(wish(from, to), side, 100.0);
            assert!(matches!(refused, Err(ApiError::Refused(_))), "{from} {to}");
        }
    }

    #[test]
    fn a_stop_that_is_set_later_follows_from_the_price_of_that_moment() {
        // The position is from long ago. What counts is that the stop is 2% behind now.
        let wish = StopWish {
            stop: 98.0,
            trailing: true,
        };
        let mut guard = Guard::new(wish, Side::Long, 100.0);
        assert_eq!(guard.stop.price, 98.0);
        guard.stop.follow(105.0);
        assert_eq!(guard.stop.price, 98.0);
        guard.stop.follow(120.0);
        assert!((guard.stop.price - 112.0).abs() < 1e-9);
    }
}
