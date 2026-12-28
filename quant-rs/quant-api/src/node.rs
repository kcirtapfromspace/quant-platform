//! Asks a node of a blockchain: what a contract answers, and what a wallet has.
//!
//! Every question only reads. A wallet is its public address here and never a key, and there is
//! nothing that signs or sends a transaction.

use std::{fmt, str::FromStr, time::Duration};

use anyhow::{bail, ensure, Context, Result};
use reqwest::Client;
use serde_json::{json, Value};
use tiny_keccak::{Hasher, Keccak};

/// A contract that asks several others at once. It has the same address on every network.
const MULTICALL: &str = "cA11bde05977b3631167028862bE2a173976CA11";

/// A node of one network.
pub struct Node {
    http: Client,
    /// For a person.
    name: &'static str,
    address: String,
}

impl Node {
    pub fn new(name: &'static str, address: String) -> Result<Self> {
        let http = quant_crypto_egress::client(&[&address])?
            .timeout(Duration::from_secs(10))
            .build()?;
        Ok(Self::with(http, name, address))
    }

    pub fn with(http: Client, name: &'static str, address: String) -> Self {
        Self {
            http,
            name,
            address,
        }
    }

    /// The newest block. What is asked about the same block belongs together: money that is on its
    /// way from a wallet into a position is never seen twice, and never missing.
    pub async fn block(&self) -> Result<Block> {
        self.ask("eth_blockNumber", json!([])).await.map(Block)
    }

    /// What a wallet has of the coin that pays for transactions, and then of each token. A token is
    /// its address and its decimals. All of it is one question, so it belongs to one block.
    pub async fn balances(
        &self,
        wallet: &Wallet,
        tokens: impl Iterator<Item = (&str, i32)>,
        at: &Block,
    ) -> Result<Vec<f64>> {
        let ask = |to: &str, signature: &str| {
            let mut data = keccak(signature.as_bytes())[..4].to_vec();
            data.extend(wallet.word());
            (address(to), data)
        };
        let mut questions = vec![ask(MULTICALL, "getEthBalance(address)")];
        let mut decimals = vec![18];
        for (token, digits) in tokens {
            questions.push(ask(token, "balanceOf(address)"));
            decimals.push(digits);
        }
        let words = questions_as_words(&questions);
        let signature = "aggregate3((address,bool,bytes)[])";
        let answers = self.call(MULTICALL, signature, &words, at).await?;
        let answers = read_answers(&answers, questions.len())?;
        let amounts = answers.iter().zip(decimals);
        amounts
            .map(|(raw, decimals)| Ok(to_int(raw)? as f64 / 10f64.powi(decimals)))
            .collect()
    }

    /// Asks a contract without changing anything (`eth_call`).
    pub async fn call(
        &self,
        contract: &str,
        signature: &str,
        words: &[Word],
        at: &Block,
    ) -> Result<Vec<Word>> {
        let mut data = String::from("0x");
        for byte in keccak(signature.as_bytes())[..4]
            .iter()
            .chain(words.iter().flatten())
        {
            data.push_str(&format!("{byte:02x}"));
        }
        let question = json!([{ "to": format!("0x{contract}"), "data": data }, at.0]);
        to_words(&self.ask("eth_call", question).await?)
    }

    pub async fn ask(&self, method: &str, params: Value) -> Result<String> {
        let request = json!({ "jsonrpc": "2.0", "id": 1, "method": method, "params": params });
        let answer = self.http.post(&self.address).json(&request).send().await;
        // The address of a node can hold a key of the operator, so errors leave it out.
        let answer = answer.map_err(|error| error.without_url())?;
        let answer = answer.error_for_status().map_err(|e| e.without_url())?;
        let answer: Value = answer.json().await.map_err(|error| error.without_url())?;
        match answer["result"].as_str() {
            Some(result) => Ok(result.into()),
            // What the node says can repeat the question, and that names a wallet.
            None => bail!(
                "The {} node refused with the code {}",
                self.name,
                answer["error"]["code"]
            ),
        }
    }
}

/// The number of a block, as the node writes it.
pub struct Block(String);

impl Block {
    pub fn newest() -> Self {
        Self("latest".into())
    }
}

/// A list of questions, of which each is allowed no failure: where the list starts, its length, the
/// place of each question, and then the questions.
fn questions_as_words(questions: &[(Word, Vec<u8>)]) -> Vec<Word> {
    let mut places = vec![uint(32), uint(questions.len() as u128)];
    let mut rest = Vec::new();
    for (contract, data) in questions {
        places.push(uint(32 * (questions.len() + rest.len()) as u128));
        rest.extend([*contract, uint(0), uint(3 * 32), uint(data.len() as u128)]);
        for part in data.chunks(32) {
            let mut word = [0; 32];
            word[..part.len()].copy_from_slice(part);
            rest.push(word);
        }
    }
    places.extend(rest);
    places
}

/// The number in each answer. They are laid out like the questions, without an address.
fn read_answers(words: &[Word], count: usize) -> Result<Vec<Word>> {
    let at = |index: usize| words.get(index).context("the node sent a short answer");
    ensure!(
        to_int(at(1)?)? == count as i128,
        "the node left out an answer"
    );
    (0..count)
        .map(|n| {
            let place = 2 + usize::try_from(to_int(at(2 + n)?)?)? / 32;
            // Whether it worked, where the bytes start, how many there are, and the bytes.
            let (worked, length) = (to_int(at(place)?)?, to_int(at(place + 2)?)?);
            ensure!(worked == 1 && length == 32, "a token sent no balance");
            Ok(*at(place + 3)?)
        })
        .collect()
}

/// The public address of a wallet, which is enough to look at it and to do nothing else. Its digits
/// are in small letters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Wallet(String);

impl Wallet {
    /// An address as a person pastes it. One with large and small letters is checked for a mistake,
    /// because that is what they are for.
    pub fn checked(text: &str) -> Result<Self> {
        let wallet: Self = text.parse()?;
        let digits = &text.trim()[2..];
        let mixed = digits.bytes().any(|d| d.is_ascii_uppercase())
            && digits.bytes().any(|d| d.is_ascii_lowercase());
        ensure!(
            !mixed || wallet.to_string()[2..] == *digits,
            "this address has a mistake in it"
        );
        ensure!(
            digits.bytes().any(|digit| digit != b'0'),
            "nobody has this address"
        );
        Ok(wallet)
    }

    pub fn word(&self) -> Word {
        address(&self.0)
    }
}

impl FromStr for Wallet {
    type Err = anyhow::Error;

    fn from_str(text: &str) -> Result<Self> {
        let hex = text.trim().strip_prefix("0x").unwrap_or_default();
        // A private key has 64 digits. It must not get here, so the message does not repeat it.
        ensure!(
            hex.len() == 40 && hex.bytes().all(|digit| digit.is_ascii_hexdigit()),
            "a wallet's address is 0x and 40 digits"
        );
        Ok(Self(hex.to_ascii_lowercase()))
    }
}

/// With large and small letters, which tell a mistake (EIP-55).
impl fmt::Display for Wallet {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let hash = keccak(self.0.as_bytes());
        let large = |at: usize| (hash[at / 2] >> (4 * (1 - at % 2))) & 0xf >= 8;
        let digits = self
            .0
            .chars()
            .enumerate()
            .map(|(at, digit)| match large(at) {
                true => digit.to_ascii_uppercase(),
                false => digit,
            });
        write!(f, "0x{}", digits.collect::<String>())
    }
}

// How contracts take and give numbers: each fills 32 bytes, highest first.
pub type Word = [u8; 32];

pub fn keccak(bytes: &[u8]) -> Word {
    let mut hash = Keccak::v256();
    let mut word = [0; 32];
    hash.update(bytes);
    hash.finalize(&mut word);
    word
}

pub fn uint(value: u128) -> Word {
    let mut word = [0; 32];
    word[16..].copy_from_slice(&value.to_be_bytes());
    word
}

pub fn int(value: i128) -> Word {
    let mut word = [if value < 0 { 0xff } else { 0 }; 32];
    word[16..].copy_from_slice(&value.to_be_bytes());
    word
}

pub fn address(hex: &str) -> Word {
    let mut word = [0; 32];
    for (byte, at) in word[12..].iter_mut().zip((0..40).step_by(2)) {
        *byte = u8::from_str_radix(&hex[at..at + 2], 16).expect("addresses are checked before");
    }
    word
}

pub fn to_int(word: &Word) -> Result<i128> {
    let (high, low) = word.split_at(16);
    let value = i128::from_be_bytes(low.try_into()?);
    let filler = if value < 0 { 0xff } else { 0 };
    ensure!(
        high.iter().all(|byte| *byte == filler),
        "a contract sent a number that is too large"
    );
    Ok(value)
}

fn to_words(hex: &str) -> Result<Vec<Word>> {
    let hex = hex.trim_start_matches("0x");
    ensure!(
        hex.is_ascii() && hex.len().is_multiple_of(64),
        "a contract sent an answer of an odd length"
    );
    let mut words = vec![[0; 32]; hex.len() / 64];
    for (at, byte) in words.iter_mut().flatten().enumerate() {
        *byte = u8::from_str_radix(&hex[2 * at..2 * at + 2], 16)?;
    }
    Ok(words)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    #[test]
    fn numbers_travel_as_contracts_expect_them() {
        assert_eq!(hex(&uint(258))[60..], *"0102");
        assert_eq!(hex(&int(-1)), "f".repeat(64));
        for value in [0, 1, -1, i128::MAX, i128::MIN, -30_000 * 10i128.pow(30)] {
            assert_eq!(to_int(&int(value)).unwrap(), value);
        }
        // Larger than any amount here. Cutting it off would turn it into a different number.
        let mut large = uint(5);
        large[3] = 1;
        assert!(to_int(&large).is_err());
        assert!(to_int(&uint(u128::MAX)).is_err());
    }

    #[test]
    fn names_hash_as_on_the_chain() {
        // The hash of nothing, as Ethereum defines it. SHA3-256 has another one.
        assert!(hex(&keccak(b"")).starts_with("c5d2460186f7233c"));
        for (name, begins) in [
            ("getUint(bytes32)", "bd02d0f5"),
            ("aggregate3((address,bool,bytes)[])", "82ad56cb"),
            ("getEthBalance(address)", "4d2301cc"),
            ("balanceOf(address)", "70a08231"),
        ] {
            assert_eq!(hex(&keccak(name.as_bytes())[..4]), begins);
        }
    }

    #[test]
    fn a_wallet_is_an_address_and_never_a_key() {
        let key = format!("0x{}", "ab".repeat(32));
        let address = format!("0x{}", "ab".repeat(20));
        for wrong in [
            "",
            "0x",
            &address[2..],
            &address[..41],
            "0xé".repeat(14).as_str(),
            &key,
        ] {
            for error in [wrong.parse::<Wallet>(), Wallet::checked(wrong)] {
                let error = error.unwrap_err().to_string();
                assert!(!error.contains("abab"), "{error}");
            }
        }
    }

    #[test]
    fn the_letters_of_an_address_tell_a_mistake() {
        // The examples of EIP-55.
        for address in [
            "0x5aAeb6053F3E94C9b9A09f33669435E7Ef1BeAed",
            "0xfB6916095ca1df60bB79Ce92cE3Ea74c37c5d359",
            "0x52908400098527886E0F7030069857D2E4169EE7",
            "0xde709f2102306220921060314715629080e2fb77",
        ] {
            let small = address.to_lowercase();
            for text in [address, &small, &format!(" {address} ")] {
                assert_eq!(Wallet::checked(text).unwrap().to_string(), address);
            }
        }
        let wrong = "0x5aAeb6053F3E94C9b9A09f33669435E7Ef1BeAeD";
        let error = Wallet::checked(wrong).unwrap_err().to_string();
        assert_eq!(error, "this address has a mistake in it");
        assert!(Wallet::checked(&format!("0x{}", "0".repeat(40))).is_err());
    }

    #[test]
    fn questions_are_laid_out_as_the_contract_expects_them() {
        let question = |to: u128, data: &[u8]| (uint(to), data.to_vec());
        let words = questions_as_words(&[question(7, &[1; 36]), question(8, &[2; 4])]);
        let number = |at: usize| to_int(&words[at]).unwrap();
        assert_eq!((number(0), number(1)), (32, 2));
        // The places count from the first of them.
        let (first, second) = (2 + number(2) as usize / 32, 2 + number(3) as usize / 32);
        assert_eq!((first, second), (4, 10));
        assert_eq!([0, 1, 2, 3].map(|n| number(first + n)), [7, 0, 96, 36]);
        assert_eq!([0, 1, 2, 3].map(|n| number(second + n)), [8, 0, 96, 4]);
        assert_eq!(words[first + 5][..5], [1, 1, 1, 1, 0]);
        assert_eq!(words.len(), 15);
    }

    #[test]
    fn a_token_that_does_not_answer_is_no_empty_wallet() {
        let answer = |worked: u128, length: u128, value: u128| {
            [32, 1, 32, worked, 64, length, value].map(uint).to_vec()
        };
        assert_eq!(read_answers(&answer(1, 32, 9), 1).unwrap(), [uint(9)]);
        for (words, count) in [
            (answer(0, 32, 9), 1),
            (answer(1, 0, 9), 1),
            (answer(1, 32, 9), 2),
            (answer(1, 32, 9)[..6].to_vec(), 1),
        ] {
            assert!(read_answers(&words, count).is_err());
        }
    }
}
