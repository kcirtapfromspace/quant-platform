use thiserror::Error;

#[derive(Debug, Error)]
pub enum DataError {
    #[error("DuckDB error: {0}")]
    DuckDb(#[from] duckdb::Error),

    #[error("HTTP error: {0}")]
    Http(#[from] reqwest::Error),

    #[error("Parse error: {0}")]
    Parse(String),

    #[error("File error: {0}")]
    Io(#[from] std::io::Error),

    /// The new prices are not good enough to replace the stored ones.
    #[error("Prices not replaced: {0}")]
    Refused(String),

    #[error("No data returned for symbols: {0:?}")]
    NoData(Vec<String>),
}
