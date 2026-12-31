//! The contracts that the trader swaps with, and the few things it asks of them. The only others
//! that it talks to are those in [`crate::gmx`].
//!
//! Every swap pays the wallet that sent it. There is no function that sends anything elsewhere.

use anyhow::{Context, Result};

use crate::chain::{call_data, uint, Action, Address, Node};

/// Uniswap's `SwapRouter02` and `QuoterV2` on Arbitrum, from its list of deployments.
pub const ROUTER: Address = Address::new("68b3465833fb72A70ecDF485E0e4C7bD8665Fc45");
const QUOTER: Address = Address::new("61fFE014bA17989E743c5F6cB21bF9697530B21e");

#[derive(Debug, PartialEq)]
pub struct Token {
    pub symbol: &'static str,
    pub address: Address,
    pub decimals: i32,
    /// The pool with USDC to use, by its fee in millionths.
    pub pool: u32,
}

/// What the wallet's cash is: the dollars that Circle itself issues on Arbitrum.
pub const USDC: Token = Token {
    symbol: "USDC",
    address: Address::new("af88d065e77c8cC2239327C5EDb3A432268e5831"),
    decimals: 6,
    pool: 0,
};
/// The older dollars, bridged from Ethereum. The trader changes them into USDC.
pub const OLD_USDC: Token = Token {
    symbol: "USDC.e",
    address: Address::new("FF970A61A04b1cA14834A43f5dE4533eBDDB5CC8"),
    decimals: 6,
    pool: 100,
};
pub const WBTC: Token = Token {
    symbol: "BTC",
    address: Address::new("2f2a2543B76A4166549F7aaB2e75Bef0aefC5B0f"),
    decimals: 8,
    pool: 500,
};
/// Ether as a token. Contracts trade this one, and one ether can always be changed into one of it.
pub const WETH: Token = Token {
    symbol: "ETH",
    address: Address::new("82aF49447D8a07e3bd95BD0d56f35241523fBab1"),
    decimals: 18,
    pool: 500,
};

impl Token {
    /// From a number of coins to the token's smallest unit, never more than that.
    pub fn units(&self, amount: f64) -> u128 {
        (amount * 10f64.powi(self.decimals)).floor().max(0.0) as u128
    }

    pub fn amount(&self, units: u128) -> f64 {
        units as f64 / 10f64.powi(self.decimals)
    }

    pub async fn balance(&self, node: &Node, of: Address, at: u64) -> Result<u128> {
        let data = call_data("balanceOf(address)", &[of.word()]);
        let balance = node.read(self.address, &data, Some(at)).await;
        balance.with_context(|| format!("the balance of {}", self.symbol))
    }

    /// How much of the token `taker` may take from the wallet: [`ROUTER`], or GMX. Other programs
    /// like to allow more than there is.
    pub async fn allowance(&self, node: &Node, of: Address, taker: Address) -> Result<u128> {
        let data = call_data("allowance(address,address)", &[of.word(), taker.word()]);
        node.read_capped(self.address, &data).await
    }

    /// Lets `taker` take this much, and no more.
    pub fn allow(&self, taker: Address, units: u128) -> Action {
        Action {
            to: self.address,
            value: 0,
            data: call_data("approve(address,uint256)", &[taker.word(), uint(units)]),
        }
    }
}

/// Changes ether into the token that contracts trade.
pub fn wrap(units: u128) -> Action {
    Action {
        to: WETH.address,
        value: units,
        data: call_data("deposit()", &[]),
    }
}

/// Changes that token back into ether, which pays the network fees.
pub fn unwrap(units: u128) -> Action {
    Action {
        to: WETH.address,
        value: 0,
        data: call_data("withdraw(uint256)", &[uint(units)]),
    }
}

/// One of the two is USDC, and the other one names the pool.
pub struct Swap<'a> {
    pub from: &'a Token,
    pub to: &'a Token,
    pub units: u128,
}

impl Swap<'_> {
    fn pool(&self) -> u32 {
        self.from.pool.max(self.to.pool)
    }

    /// What the pool would pay now.
    pub async fn quote(&self, node: &Node) -> Result<u128> {
        let signature = "quoteExactInputSingle((address,address,uint256,uint24,uint160))";
        let words = [
            self.from.address.word(),
            self.to.address.word(),
            uint(self.units),
            uint(self.pool().into()),
            uint(0),
        ];
        let quote = node.read(QUOTER, &call_data(signature, &words), None).await;
        quote.context("Uniswap has no price for this swap")
    }

    /// Pays the owner at least `least`, before `deadline` in seconds, or changes nothing.
    pub fn action(&self, owner: Address, least: u128, deadline: u64) -> Action {
        let signature =
            "exactInputSingle((address,address,uint24,address,uint256,uint256,uint160))";
        let mut swap = call_data(
            signature,
            &[
                self.from.address.word(),
                self.to.address.word(),
                uint(self.pool().into()),
                owner.word(),
                uint(self.units),
                uint(least),
                uint(0),
            ],
        );
        // A list with one text: where the list starts, its length, where the text starts, its length.
        let words = [
            uint(deadline.into()),
            uint(64),
            uint(1),
            uint(32),
            uint(swap.len() as u128),
        ];
        swap.resize(swap.len().next_multiple_of(32), 0);
        let mut data = call_data("multicall(uint256,bytes[])", &words);
        data.extend(swap);
        Action {
            to: ROUTER,
            value: 0,
            data,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chain::hex;

    #[test]
    fn functions_have_their_published_names() {
        let start = |action: Action| hex(&action.data[..4]);
        assert_eq!(start(USDC.allow(ROUTER, 1)), "0x095ea7b3");
        assert_eq!(start(wrap(1)), "0xd0e30db0");
        assert_eq!(start(unwrap(1)), "0x2e1a7d4d");
    }

    /// Made with `cast calldata` of Foundry.
    #[test]
    fn a_swap_pays_its_owner_and_is_packed_as_another_program_does() {
        let owner = Address::new("f39Fd6e51aad88F6F4ce6aB8827279cffFb92266");
        let swap = Swap {
            from: &USDC,
            to: &WETH,
            units: 5_000_000,
        };
        let action = swap.action(owner, 3_100_000_000_000_000, 1_800_000_000);
        assert_eq!((action.to, action.value), (ROUTER, 0));
        assert_eq!(hex(&action.data), include_str!("swap.hex").trim());
    }

    #[test]
    fn amounts_are_cut_and_never_rounded_up() {
        assert_eq!(USDC.units(1.999_999_9), 1_999_999);
        assert_eq!(WBTC.units(-1.0), 0);
        assert_eq!(WETH.amount(1_500_000_000_000_000_000), 1.5);
    }
}
