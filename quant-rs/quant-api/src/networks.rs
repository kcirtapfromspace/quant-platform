//! The networks on which wallets are looked at, and the tokens that are counted there.
//!
//! A node cannot tell every token of an address, so this is a list of well-known ones. Each is worth
//! what GMX says about its coin, so no other service hears of the prices either.

use anyhow::Result;
use serde::Serialize;

use crate::node::Node;

/// What a token is worth, whatever it is called on a network. The address is the one on Arbitrum
/// under which GMX tells the price.
#[derive(Debug, PartialEq)]
pub struct Coin {
    pub symbol: &'static str,
    pub address: &'static str,
    pub decimals: i32,
    /// Whether it is worth a dollar, so that it is no bet on anything.
    pub dollar: bool,
}

const fn coin(symbol: &'static str, address: &'static str, decimals: i32) -> Coin {
    Coin {
        symbol,
        address,
        decimals,
        dollar: false,
    }
}

const fn dollar(symbol: &'static str, address: &'static str, decimals: i32) -> Coin {
    Coin {
        dollar: true,
        ..coin(symbol, address, decimals)
    }
}

pub static ETH: Coin = coin("ETH", "82aF49447D8a07e3bd95BD0d56f35241523fBab1", 18);
static BTC: Coin = coin("BTC", "47904963fc8b2340414262125aF798B9655E58Cd", 8);
static WSTETH: Coin = coin("wstETH", "5979D7b546E38E414F7E9822514be443A4800529", 18);
static ARB: Coin = coin("ARB", "912CE59144191C1204E64559FE8253a0e49E6548", 18);
static GMX: Coin = coin("GMX", "fc5A1A6EB076a2C7aD06eD22C90d7E710E35ad0a", 18);
static LINK: Coin = coin("LINK", "f97f4df75117a78c1A5a0DBb814Af92458539FB4", 18);
static UNI: Coin = coin("UNI", "Fa7F8980b0f1E64A2062791cc3b0871572f1F7f0", 18);
static AAVE: Coin = coin("AAVE", "ba5DdD1f9d7F570dc94a51479a000E3BCE967196", 18);
static PENDLE: Coin = coin("PENDLE", "0c880f6761F1af8d9Aa9C466984b80DAb9a8c9e8", 18);
static LDO: Coin = coin("LDO", "9D678B4Dd38a6E01df8090aEB7974aD71142b05f", 18);
static CRV: Coin = coin("CRV", "e5f01aeAcc8288E9838A60016AB00d7b6675900b", 18);
static ENA: Coin = coin("ENA", "fe1Aac2CD9C5cC77b58EeCfE75981866ed0c8b7a", 18);
static PEPE: Coin = coin("PEPE", "25d887Ce7a35172C62FeBFD67a1856F20FaEbB00", 18);
static SHIB: Coin = coin("SHIB", "3E57D02f9d196873e55727382974b02EdebE6bfd", 18);
static AERO: Coin = coin("AERO", "Ecc5eb985Ddbb8335b175b0A2A1144E4c978F1f6", 18);
static VIRTUAL: Coin = coin("VIRTUAL", "B6672496214C90134A9223894e709F26A5eED362", 18);
static MORPHO: Coin = coin("MORPHO", "F67b2a901D674B443Fa9f6DB2A689B37c07fD4fE", 18);
static USDC: Coin = dollar("USDC", "af88d065e77c8cC2239327C5EDb3A432268e5831", 6);
static USDC_E: Coin = dollar("USDC.e", "FF970A61A04b1cA14834A43f5dE4533eBDDB5CC8", 6);
static USDT: Coin = dollar("USDT", "Fd086bC7CD5C481DCC9C85ebE478A1C0b69FCbb9", 6);
static USDE: Coin = dollar("USDe", "5d3a1Ff2b6BAb83b63cd9AD0787074081a52ef34", 18);

/// A token as it is called on one network.
#[derive(Debug, PartialEq)]
pub struct Token {
    pub symbol: &'static str,
    pub address: &'static str,
    pub decimals: i32,
    pub coin: &'static Coin,
}

const fn token(address: &'static str, coin: &'static Coin) -> Token {
    named(coin.symbol, address, coin.decimals, coin)
}

const fn named(
    symbol: &'static str,
    address: &'static str,
    decimals: i32,
    coin: &'static Coin,
) -> Token {
    Token {
        symbol,
        address,
        decimals,
        coin,
    }
}

/// On all of them ETH pays for the transactions. It is counted too, and is not in `tokens`.
#[derive(Debug, PartialEq)]
pub struct Network {
    pub key: &'static str,
    pub name: &'static str,
    /// A public node that needs no account.
    node: &'static str,
    pub tokens: &'static [Token],
}

static ON_ARBITRUM: [Token; 17] = [
    token("af88d065e77c8cC2239327C5EDb3A432268e5831", &USDC),
    token("FF970A61A04b1cA14834A43f5dE4533eBDDB5CC8", &USDC_E),
    token("Fd086bC7CD5C481DCC9C85ebE478A1C0b69FCbb9", &USDT),
    named("WETH", "82aF49447D8a07e3bd95BD0d56f35241523fBab1", 18, &ETH),
    named("WBTC", "2f2a2543B76A4166549F7aaB2e75Bef0aefC5B0f", 8, &BTC),
    token("912CE59144191C1204E64559FE8253a0e49E6548", &ARB),
    token("fc5A1A6EB076a2C7aD06eD22C90d7E710E35ad0a", &GMX),
    token("f97f4df75117a78c1A5a0DBb814Af92458539FB4", &LINK),
    token("Fa7F8980b0f1E64A2062791cc3b0871572f1F7f0", &UNI),
    token("ba5DdD1f9d7F570dc94a51479a000E3BCE967196", &AAVE),
    token("0c880f6761F1af8d9Aa9C466984b80DAb9a8c9e8", &PENDLE),
    token("13Ad51ed4F1B7e9Dc168d8a00cB3f4dDD85EfA60", &LDO),
    token("11cDb42B0EB46D95f990BeDD4695A6e3fA034978", &CRV),
    token("5979D7b546E38E414F7E9822514be443A4800529", &WSTETH),
    token("5d3a1Ff2b6BAb83b63cd9AD0787074081a52ef34", &USDE),
    named("cbBTC", "cbB7C0000aB88B473b1f5aFd9ef808440eed33Bf", 8, &BTC),
    named("tBTC", "6c84a8f1c29108F47a79964b5Fe888D4f4D0dE40", 18, &BTC),
];
static ON_ETHEREUM: [Token; 18] = [
    token("A0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48", &USDC),
    token("dAC17F958D2ee523a2206206994597C13D831ec7", &USDT),
    token("4c9EDD5852cd905f086C759E8383e09bff1E68B3", &USDE),
    named("WETH", "C02aaA39b223FE8D0A0e5C4F27eAD9083C756Cc2", 18, &ETH),
    named("WBTC", "2260FAC5E5542a773Aa44fBCfeDf7C193bc2C599", 8, &BTC),
    named("cbBTC", "cbB7C0000aB88B473b1f5aFd9ef808440eed33Bf", 8, &BTC),
    named("tBTC", "18084fbA666a33d37592fA2633fD49a74DD93a88", 18, &BTC),
    token("7f39C581F595B53c5cb19bD0b3f8dA6c935E2Ca0", &WSTETH),
    token("514910771AF9Ca656af840dff83E8264EcF986CA", &LINK),
    token("1f9840a85d5aF5bf1D1762F925BDADdC4201F984", &UNI),
    token("7Fc66500c84A76Ad7e9c93437bFc5Ac33E2DDaE9", &AAVE),
    token("5A98FcBEA516Cf06857215779Fd812CA3beF1B32", &LDO),
    token("D533a949740bb3306d119CC777fa900bA034cd52", &CRV),
    token("57e114B691Db790C35207b2e685D4A43181e6061", &ENA),
    token("808507121B80c02388fAd14726482e061B8da827", &PENDLE),
    token("6982508145454Ce325dDbE47a25d4ec3d2311933", &PEPE),
    token("95aD61b0a150d79219dCF64E1E6Cc01f0B64C4cE", &SHIB),
    token("B50721BCf8d664c30412Cfbc6cf7a15145234ad1", &ARB),
];
static ON_BASE: [Token; 9] = [
    token("833589fCD6eDb6E08f4c7C32D4f71b54bdA02913", &USDC),
    named(
        "USDbC",
        "d9aAEc86B65D86f6A7B5B1b0c42FFA531710b6CA",
        6,
        &USDC,
    ),
    token("fde4C96c8593536E31F229EA8f37b2ADa2699bb2", &USDT),
    named("WETH", "4200000000000000000000000000000000000006", 18, &ETH),
    named("cbBTC", "cbB7C0000aB88B473b1f5aFd9ef808440eed33Bf", 8, &BTC),
    token("c1CBa3fCea344f92D9239c08C0568f6F2F0ee452", &WSTETH),
    token("940181a94A35A4569E4529A3CDfB74e38FD98631", &AERO),
    token("0b3e328455c4059EEb9e3f84b5543F74E24e7E1b", &VIRTUAL),
    token("BAa5CC21fd487B8Fcc2F632f3F4E8D37262a0842", &MORPHO),
];

/// This one is always looked at. GMX is here, and its node is the one of [`crate::gmx::Gmx`].
pub static ARBITRUM: Network = Network {
    key: "arbitrum",
    name: "Arbitrum",
    node: "https://arb1.arbitrum.io/rpc",
    tokens: &ON_ARBITRUM,
};
/// These two are off until the operator turns them on, because the gateway for crypto traffic has
/// to let their nodes through first.
pub static OTHERS: [Network; 2] = [
    Network {
        key: "ethereum",
        name: "Ethereum",
        node: "https://ethereum-rpc.publicnode.com",
        tokens: &ON_ETHEREUM,
    },
    Network {
        key: "base",
        name: "Base",
        node: "https://base-rpc.publicnode.com",
        tokens: &ON_BASE,
    },
];

/// A network that the operator turned on.
#[derive(Clone, Debug)]
pub struct On {
    pub network: &'static Network,
    /// Another node than the public one. Tests have their own.
    pub node: Option<String>,
}

impl On {
    /// By the name of the setting.
    pub fn read(key: &str) -> Result<Self> {
        let network = OTHERS.iter().find(|network| network.key == key);
        let network = network.ok_or_else(|| {
            let known: Vec<_> = OTHERS.iter().map(|network| network.key).collect();
            anyhow::anyhow!("{key} is no network that can be turned on. There are: {known:?}")
        })?;
        Ok(Self {
            network,
            node: None,
        })
    }

    pub(crate) fn node(&self) -> Result<Node> {
        let address = self.node.clone();
        let address = address.unwrap_or_else(|| self.network.node.into());
        Node::new(self.network.name, address)
    }
}

/// How a network took part in the value of a wallet.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum State {
    Counted,
    /// It is on, and has not answered for a while. What is there is missing in the value.
    Silent,
    Off,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::node::Wallet;

    #[test]
    fn every_token_has_an_address_without_a_mistake() {
        for network in OTHERS.iter().chain([&ARBITRUM]) {
            for (at, token) in network.tokens.iter().enumerate() {
                let name = format!("{} on {}", token.symbol, network.name);
                for address in [token.address, token.coin.address] {
                    let read = Wallet::checked(&format!("0x{address}"));
                    assert!(read.is_ok(), "{name}: {address}");
                }
                let twice = |other: &Token| {
                    other.symbol == token.symbol
                        || other.address.eq_ignore_ascii_case(token.address)
                };
                assert!(
                    !network.tokens[..at].iter().any(twice),
                    "{name} is there twice"
                );
            }
        }
    }

    #[test]
    fn only_known_networks_can_be_turned_on() {
        assert_eq!(On::read("base").unwrap().network.name, "Base");
        assert!(On::read("arbitrum").is_err() && On::read("").is_err());
    }
}
