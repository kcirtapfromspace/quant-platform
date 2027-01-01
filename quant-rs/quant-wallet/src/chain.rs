//! Talks to an Arbitrum node: reads, and signs and sends transactions.
//!
//! The node is not trusted with anything but news. It never sees the key, and what gets signed names
//! its contract, its amount and its smallest acceptable result.

use std::{fmt, time::Duration};

use anyhow::{bail, ensure, Context, Result};
use k256::ecdsa::SigningKey;
use reqwest::StatusCode;
use serde_json::{json, Value};
use tiny_keccak::{Hasher, Keccak};
use tokio::time::sleep;

pub const ARBITRUM: u64 = 42161;

// ── Numbers and names as contracts take them ──────────────────────────────────

/// 32 bytes, highest first.
pub type Word = [u8; 32];

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Address(pub [u8; 20]);

impl Address {
    /// From 40 digits without 0x. For the fixed contracts, so a wrong one does not compile.
    pub const fn new(hex: &str) -> Self {
        let hex = hex.as_bytes();
        assert!(hex.len() == 40, "an address has 40 digits");
        let mut bytes = [0; 20];
        let mut at = 0;
        while at < 20 {
            bytes[at] = digit(hex[2 * at]) * 16 + digit(hex[2 * at + 1]);
            at += 1;
        }
        Self(bytes)
    }

    pub fn word(self) -> Word {
        let mut word = [0; 32];
        word[12..].copy_from_slice(&self.0);
        word
    }
}

const fn digit(letter: u8) -> u8 {
    match letter {
        b'0'..=b'9' => letter - b'0',
        b'a'..=b'f' => letter - b'a' + 10,
        b'A'..=b'F' => letter - b'A' + 10,
        _ => panic!("not a hexadecimal digit"),
    }
}

impl fmt::Display for Address {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&hex(&self.0))
    }
}

impl fmt::Debug for Address {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{self}")
    }
}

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

pub fn number(word: &[u8]) -> Result<u128> {
    ensure!(
        word.len() == 32 && word[..16].iter().all(|byte| *byte == 0),
        "the node sent a number that is too large"
    );
    Ok(u128::from_be_bytes(word[16..].try_into()?))
}

/// What a contract answers when it is more than one number: words, and places of longer things that
/// are counted from where the word stands that names them.
#[derive(Clone, Copy)]
pub struct Answer<'a>(pub &'a [u8]);

impl<'a> Answer<'a> {
    pub fn word(self, at: usize) -> Result<Word> {
        let bytes = self.0.get(32 * at..32 * at + 32);
        Ok(bytes
            .context("a contract sent a short answer")?
            .try_into()?)
    }

    pub fn number(self, at: usize) -> Result<u128> {
        number(&self.word(at)?)
    }

    pub fn address(self, at: usize) -> Result<Address> {
        Ok(Address(self.word(at)?[12..].try_into()?))
    }

    pub fn yes(self, at: usize) -> Result<bool> {
        Ok(self.number(at)? != 0)
    }

    /// The longer thing whose place is in this word.
    pub fn follow(self, at: usize) -> Result<Self> {
        let start = usize::try_from(self.number(at)?)?;
        let rest = self.0.get(start..);
        rest.map(Self).context("a contract sent a short answer")
    }

    /// The items of a list whose length and places are here.
    pub fn items(self) -> Result<Vec<Self>> {
        let rest = Self(self.0.get(32..).unwrap_or_default());
        let count = usize::try_from(self.number(0)?)?;
        ensure!(count <= rest.0.len() / 32, "a contract sent a short answer");
        (0..count).map(|at| rest.follow(at)).collect()
    }

    /// The bytes of a text whose length is here.
    pub fn bytes(self) -> Result<&'a [u8]> {
        let length = usize::try_from(self.number(0)?)?;
        let rest = self.0.get(32..).unwrap_or_default();
        rest.get(..length).context("a contract sent a short answer")
    }
}

/// The start of a call's data: which function, and its fixed-size arguments.
pub fn call_data(signature: &str, words: &[Word]) -> Vec<u8> {
    let mut data = keccak(signature.as_bytes())[..4].to_vec();
    data.extend(words.iter().flatten());
    data
}

pub fn hex(bytes: &[u8]) -> String {
    let digits = bytes.iter().map(|byte| format!("{byte:02x}"));
    format!("0x{}", digits.collect::<String>())
}

pub fn from_hex(text: &str) -> Result<Vec<u8>> {
    let digits = text.strip_prefix("0x").unwrap_or(text);
    ensure!(
        digits.len().is_multiple_of(2) && digits.bytes().all(|digit| digit.is_ascii_hexdigit()),
        "not a hexadecimal text"
    );
    (0..digits.len())
        .step_by(2)
        .map(|at| Ok(u8::from_str_radix(&digits[at..at + 2], 16)?))
        .collect()
}

pub fn quantity(value: &Value) -> Result<u128> {
    let text = value.as_str().context("the node sent no number")?;
    Ok(u128::from_str_radix(text.trim_start_matches("0x"), 16)?)
}

// ── Transactions ──────────────────────────────────────────────────────────────

/// Something to do on the chain, before it has a number and a price.
#[derive(Clone, Debug, PartialEq)]
pub struct Action {
    pub to: Address,
    /// Ether to send along, in its smallest unit.
    pub value: u128,
    pub data: Vec<u8>,
}

/// A transaction with the fee rules of EIP-1559.
pub struct Transaction {
    pub nonce: u64,
    pub gas: u64,
    pub max_fee: u128,
    pub action: Action,
}

pub struct Signed {
    pub hash: String,
    pub raw: String,
}

impl Transaction {
    pub fn sign(&self, key: &SigningKey) -> Result<Signed> {
        let Action { to, value, data } = &self.action;
        let fields = [
            rlp_number(ARBITRUM.into()),
            rlp_number(self.nonce.into()),
            // Arbitrum takes transactions in the order in which they arrive, so a tip buys nothing.
            rlp_number(0),
            rlp_number(self.max_fee),
            rlp_number(self.gas.into()),
            rlp_bytes(&to.0),
            rlp_number(*value),
            rlp_bytes(data),
            rlp_list(&[]),
        ];
        let digest = keccak(&typed(&fields));
        let (signature, recovery) = key
            .sign_prehash_recoverable(&digest)
            .map_err(|_| anyhow::anyhow!("could not sign"))?;
        let (r, s) = signature.split_bytes();
        let mut all = fields.to_vec();
        all.push(rlp_number(recovery.is_y_odd().into()));
        all.push(rlp_bytes(without_zeros(&r)));
        all.push(rlp_bytes(without_zeros(&s)));
        let raw = typed(&all);
        Ok(Signed {
            hash: hex(&keccak(&raw)),
            raw: hex(&raw),
        })
    }
}

fn typed(fields: &[Vec<u8>]) -> Vec<u8> {
    let mut bytes = vec![2];
    bytes.extend(rlp_list(fields));
    bytes
}

fn without_zeros(bytes: &[u8]) -> &[u8] {
    let zeros = bytes.iter().take_while(|byte| **byte == 0).count();
    &bytes[zeros..]
}

fn rlp_number(value: u128) -> Vec<u8> {
    rlp_bytes(without_zeros(&value.to_be_bytes()))
}

fn rlp_bytes(bytes: &[u8]) -> Vec<u8> {
    match bytes {
        [byte] if *byte < 0x80 => vec![*byte],
        _ => rlp_with_length(0x80, bytes),
    }
}

fn rlp_list(items: &[Vec<u8>]) -> Vec<u8> {
    rlp_with_length(0xc0, &items.concat())
}

fn rlp_with_length(kind: u8, bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len() + 9);
    if bytes.len() < 56 {
        out.push(kind + bytes.len() as u8);
    } else {
        let length = (bytes.len() as u64).to_be_bytes();
        let length = without_zeros(&length);
        out.push(kind + 55 + length.len() as u8);
        out.extend(length);
    }
    out.extend(bytes);
    out
}

/// The address that belongs to a private key.
pub fn address_of(key: &SigningKey) -> Address {
    let point = key.verifying_key().to_encoded_point(false);
    let hash = keccak(&point.as_bytes()[1..]);
    Address(hash[12..].try_into().expect("20 bytes"))
}

// ── The node ──────────────────────────────────────────────────────────────────

pub struct Node {
    http: reqwest::Client,
    url: String,
}

/// What became of a transaction.
pub struct Receipt {
    pub worked: bool,
    /// In the smallest unit of ether.
    pub fee: u128,
    pub block: u64,
    logs: Vec<Value>,
}

impl Receipt {
    /// From a node's answer.
    pub fn read(answer: &Value) -> Result<Self> {
        let gas = quantity(&answer["gasUsed"])?;
        Ok(Self {
            worked: quantity(&answer["status"])? == 1,
            fee: gas * quantity(&answer["effectiveGasPrice"])?,
            block: quantity(&answer["blockNumber"])?.try_into()?,
            logs: (answer["logs"].as_array())
                .context("a receipt without its notes")?
                .clone(),
        })
    }

    pub fn logs(&self) -> &[Value] {
        &self.logs
    }

    /// How much of a token arrived at an address.
    pub fn received(&self, token: Address, by: Address) -> Result<u128> {
        self.moved(token, None, Some(by))
    }

    /// How much of a token left an address.
    pub fn sent(&self, token: Address, by: Address) -> Result<u128> {
        self.moved(token, Some(by), None)
    }

    /// How much of a token went from one address to another. A side that is missing is anyone.
    pub fn moved(
        &self,
        token: Address,
        from: Option<Address>,
        to: Option<Address>,
    ) -> Result<u128> {
        let transfer = hex(&keccak(b"Transfer(address,address,uint256)"));
        let is = |value: &Value, text: String| value.as_str().map(str::to_lowercase) == Some(text);
        let mut sum = 0u128;
        for log in &self.logs {
            let topics = &log["topics"];
            if is(&log["address"], token.to_string())
                && is(&topics[0], transfer.clone())
                && from.is_none_or(|from| is(&topics[1], hex(&from.word())))
                && to.is_none_or(|to| is(&topics[2], hex(&to.word())))
            {
                let amount = from_hex(log["data"].as_str().unwrap_or_default())?;
                sum += number(&amount)?;
            }
        }
        Ok(sum)
    }
}

impl Node {
    pub fn new(url: String) -> Result<Self> {
        let http = quant_crypto_egress::client(&[&url])?
            .timeout(Duration::from_secs(15))
            .build()?;
        Ok(Self { http, url })
    }

    /// The address of a node can hold a key, so errors do not repeat it.
    async fn ask(&self, method: &str, params: Value) -> Result<Value> {
        self.ask_again_after(&[1, 3], method, params).await
    }

    async fn ask_again_after(&self, pauses: &[u64], method: &str, params: Value) -> Result<Value> {
        let request = json!({ "jsonrpc": "2.0", "id": 1, "method": method, "params": params });
        let mut pauses = pauses.iter().copied();
        let answer = loop {
            let answer = self.http.post(&self.url).json(&request).send().await;
            let answer = (answer.map_err(reqwest::Error::without_url))
                .context("the Arbitrum node does not answer")?;
            // Some nodes put a refusal and its reason into an answer with an error status.
            let status = answer.status();
            let answer: Value = (answer.json().await.map_err(reqwest::Error::without_url))
                .with_context(|| format!("the Arbitrum node answered {status}"))?;
            // A public node serves everybody, and sometimes that is too much for a moment.
            let code = answer["error"]["code"].as_i64();
            let busy =
                status == StatusCode::TOO_MANY_REQUESTS || matches!(code, Some(429 | -32005));
            match pauses.next() {
                Some(pause) if busy => sleep(Duration::from_secs(pause)).await,
                _ => break answer,
            }
        };
        match answer.get("error") {
            Some(error) => bail!("the Arbitrum node refused: {}", error["message"]),
            None => Ok(answer["result"].clone()),
        }
    }

    pub async fn chain(&self) -> Result<u128> {
        quantity(&self.ask("eth_chainId", json!([])).await?)
    }

    /// The newest block. What is read "at" it belongs together, whichever of its machines answers.
    pub async fn block(&self) -> Result<u64> {
        let number = self.ask("eth_blockNumber", json!([])).await?;
        Ok(quantity(&number)?.try_into()?)
    }

    pub async fn ether(&self, of: Address, at: u64) -> Result<u128> {
        let params = json!([of.to_string(), format!("{at:#x}")]);
        quantity(&self.ask("eth_getBalance", params).await?)
    }

    /// How many transactions of an address are in the chain: the number of its next one.
    pub async fn count(&self, of: Address) -> Result<u64> {
        let params = json!([of.to_string(), "latest"]);
        let count = self.ask("eth_getTransactionCount", params).await?;
        Ok(quantity(&count)?.try_into()?)
    }

    /// The transaction of an address with this number, and its block. Missing if it was not sent between
    /// these two blocks.
    pub async fn sent_by(
        &self,
        of: Address,
        nonce: u64,
        (mut before, mut after): (u64, u64),
    ) -> Result<Option<(String, u64)>> {
        let is_used = async |at: u64| -> Result<bool> {
            let params = json!([of.to_string(), format!("{at:#x}")]);
            let count = self.ask("eth_getTransactionCount", params).await?;
            Ok(quantity(&count)? > nonce.into())
        };
        if is_used(before).await? || !is_used(after).await? {
            return Ok(None);
        }
        while after - before > 1 {
            let middle = before + (after - before) / 2;
            if is_used(middle).await? {
                after = middle;
            } else {
                before = middle;
            }
        }
        let params = json!([format!("{after:#x}"), true]);
        let block = self.ask("eth_getBlockByNumber", params).await?;
        let all = block["transactions"].as_array();
        let mut all = all
            .context("the node sent a block without its transactions")?
            .iter();
        let found = all.find(|one| {
            let by = one["from"].as_str().unwrap_or_default();
            let is_it = quantity(&one["nonce"]).is_ok_and(|known| known == nonce.into());
            is_it && by.eq_ignore_ascii_case(&of.to_string())
        });
        let Some(found) = found else {
            return Ok(None);
        };
        // Only a real one says that another one has the number.
        let hash = found["hash"].as_str().unwrap_or_default();
        let is_real = hash.starts_with("0x") && from_hex(hash).is_ok_and(|hash| hash.len() == 32);
        ensure!(is_real, "the node sent a transaction without its name");
        Ok(Some((hash.to_owned(), after)))
    }

    /// Asks a contract without changing anything, and reads the first number of the answer.
    pub async fn read(&self, contract: Address, data: &[u8], at: Option<u64>) -> Result<u128> {
        number(&self.first_word(contract, data, at).await?)
    }

    /// The same, for a number that may be larger than any amount: then it is the largest one.
    pub async fn read_capped(&self, contract: Address, data: &[u8]) -> Result<u128> {
        let word = self.first_word(contract, data, None).await?;
        Ok(number(&word).unwrap_or(u128::MAX))
    }

    async fn first_word(&self, contract: Address, data: &[u8], at: Option<u64>) -> Result<Word> {
        Answer(&self.call(contract, data, at).await?).word(0)
    }

    /// The same, with all of the answer.
    pub async fn call(&self, contract: Address, data: &[u8], at: Option<u64>) -> Result<Vec<u8>> {
        let at = at.map_or("latest".into(), |block| format!("{block:#x}"));
        let params = json!([{ "to": contract.to_string(), "data": hex(data) }, at]);
        let answer = self.ask("eth_call", params).await?;
        from_hex(answer.as_str().unwrap_or_default())
    }

    /// What a contract noted between two blocks. A topic that is missing can be anything.
    pub async fn notes(
        &self,
        contract: Address,
        topics: &[Option<Word>],
        (from, to): (u64, u64),
    ) -> Result<Vec<Value>> {
        let topics: Vec<_> = (topics.iter())
            .map(|topic| topic.map(|topic| hex(&topic)))
            .collect();
        let params = json!([{
            "address": contract.to_string(), "topics": topics,
            "fromBlock": format!("{from:#x}"), "toBlock": format!("{to:#x}"),
        }]);
        let notes = self.ask("eth_getLogs", params).await?;
        let notes = notes.as_array().cloned();
        notes.context("the Arbitrum node sent no list of notes")
    }

    /// When a block was made, in seconds. This machine's clock may be wrong.
    pub async fn time(&self, block: u64) -> Result<u128> {
        let ask = json!([format!("{block:#x}"), false]);
        let block = self.ask("eth_getBlockByNumber", ask).await?;
        quantity(&block["timestamp"])
    }

    pub async fn base_fee(&self) -> Result<u128> {
        let block = self
            .ask("eth_getBlockByNumber", json!(["latest", false]))
            .await?;
        quantity(&block["baseFeePerGas"])
    }

    /// Tries an action without doing it. Fails when the action would.
    pub async fn work(&self, from: Address, action: &Action) -> Result<u64> {
        let params = json!([{
            "from": from.to_string(), "to": action.to.to_string(),
            "value": format!("{:#x}", action.value), "data": hex(&action.data),
        }]);
        Ok(quantity(&self.ask("eth_estimateGas", params).await?)?.try_into()?)
    }

    /// Only once: before it is sent again somebody has to ask whether it still may be.
    pub async fn send(&self, raw: &str) -> Result<()> {
        let send = "eth_sendRawTransaction";
        self.ask_again_after(&[], send, json!([raw])).await?;
        Ok(())
    }

    /// Missing while the transaction is not in the chain.
    pub async fn receipt(&self, hash: &str) -> Result<Option<Receipt>> {
        let answer = self.ask("eth_getTransactionReceipt", json!([hash])).await?;
        // Without its notes nobody knows what it did, so it is as good as none.
        if answer.is_null() || !answer["logs"].is_array() {
            return Ok(None);
        }
        let of = answer["transactionHash"].as_str().unwrap_or_default();
        ensure!(
            of.eq_ignore_ascii_case(hash),
            "the node sent the receipt of another transaction"
        );
        Receipt::read(&answer).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first account of every test chain. Its key is public.
    const KEY: &str = "ac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80";

    fn key() -> SigningKey {
        SigningKey::from_slice(&from_hex(KEY).unwrap()).unwrap()
    }

    #[test]
    fn a_key_has_its_known_address() {
        let known = Address::new("f39Fd6e51aad88F6F4ce6aB8827279cffFb92266");
        assert_eq!(address_of(&key()), known);
        assert_eq!(
            known.to_string(),
            "0xf39fd6e51aad88f6f4ce6ab8827279cfffb92266"
        );
    }

    /// Made with `cast mktx` of Foundry, from the same key and numbers.
    #[test]
    fn a_signed_transaction_is_the_one_that_another_program_makes() {
        let transaction = Transaction {
            nonce: 7,
            gas: 210_000,
            max_fee: 40_000_000,
            action: Action {
                to: Address::new("82aF49447D8a07e3bd95BD0d56f35241523fBab1"),
                value: 123_456_789,
                data: call_data("deposit()", &[]),
            },
        };
        let raw = "0x02f87182a4b107808402625a00830334509482af49447d8a07e3bd95bd0d56f35241523fbab1\
                   84075bcd1584d0e30db0c080a0e8b84064900885955b6595f7823b963fb5689bff970622745e89250a\
                   ca7e446ba010f3ad86af4e606c3e713cdac27be6ee4f1af7a3a70caeba88a58292baf11932";
        assert_eq!(transaction.sign(&key()).unwrap().raw, raw);
    }

    #[test]
    fn lists_and_texts_are_packed_as_published() {
        assert_eq!(rlp_bytes(b"dog"), b"\x83dog");
        assert_eq!(
            rlp_list(&[rlp_bytes(b"cat"), rlp_bytes(b"dog")]),
            b"\xc8\x83cat\x83dog"
        );
        assert_eq!(
            (rlp_number(0), rlp_number(15), rlp_number(1024)),
            (vec![0x80], vec![0x0f], vec![0x82, 0x04, 0x00])
        );
        assert_eq!(rlp_list(&[]), [0xc0]);
        let long = rlp_bytes(&[7; 56]);
        assert_eq!((long[0], long[1], long.len()), (0xb8, 56, 58));
    }

    /// A node that is busy for the first requests, in one of the two ways to say so.
    async fn busy_node(for_the_first: usize, status: StatusCode, code: i64) -> Node {
        let asked = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let answer = move || {
            let first = asked.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < for_the_first;
            async move {
                let busy = json!({ "error": { "code": code, "message": "Too Many Requests" } });
                match first {
                    true => (status, axum::Json(busy)),
                    false => (StatusCode::OK, axum::Json(json!({ "result": "0xa4b1" }))),
                }
            }
        };
        let app = axum::Router::new().fallback(answer);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        Node::new(address).unwrap()
    }

    #[tokio::test]
    async fn a_busy_node_is_asked_again_but_not_forever() {
        let (one, two, three) = tokio::join!(
            busy_node(1, StatusCode::TOO_MANY_REQUESTS, 0),
            busy_node(1, StatusCode::OK, 429),
            busy_node(9, StatusCode::TOO_MANY_REQUESTS, 429),
        );
        let (one, two, three) = tokio::join!(one.chain(), two.chain(), three.chain());
        assert_eq!((one.unwrap(), two.unwrap()), (42_161, 42_161));
        assert!(three.unwrap_err().to_string().contains("Too Many Requests"));
    }

    #[test]
    fn large_numbers_are_refused_and_not_cut() {
        assert_eq!(number(&uint(77)).unwrap(), 77);
        let mut word = uint(77);
        word[3] = 1;
        assert!(number(&word).is_err());
        assert!(from_hex("0xzz").is_err() && from_hex("0x123").is_err());
    }

    #[test]
    fn a_receipt_without_its_notes_says_nothing() {
        let mut answer = json!({
            "status": "0x1", "gasUsed": "0x1", "effectiveGasPrice": "0x1", "blockNumber": "0x9",
            "logs": [],
        });
        assert!(Receipt::read(&answer).unwrap().worked);
        answer.as_object_mut().unwrap().remove("logs");
        assert!(Receipt::read(&answer).is_err());
    }
}
