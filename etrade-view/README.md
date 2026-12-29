# E*TRADE on the quant dashboard

The owner's accounts at E*TRADE, for the overview of the dashboard: a login, what is in the accounts,
what they were worth, what needs a decision, and orders. The dashboard shows it
(`../frontend/src/components/Etrade.tsx`), and this small program answers at `/etrade/` on the same
address, behind the same login. It is a program of its own because it has the key: the trading
programs in `../quant-rs` do not build, use or contain it.

## Orders

An order needs a person twice. First `orders/preview` asks E*TRADE what it would do. Then
`orders/send` takes only the number of that preview, and sends exactly that order: once, and within
three minutes. After an unclear answer nothing is sent again. No strategy is connected to this, and
none may be.

It can sell or buy back what is held, set a stop for it, buy stocks and funds with the account's own
cash, and cancel a waiting order. It does not sell short, open options or borrow.

| Setting | |
| --- | --- |
| `REAL_ORDERS` | `on` sends orders to the real accounts. With anything else they end with the preview |
| `LARGEST_BUY` | The most dollars that one order may buy for. 1000 when missing |
| `/key` | The files `key` and `secret` of E*TRADE's production key |
| `/practice` | The same of the sandbox key. Without it there is no practice |
| `/history` | A folder that stays, for `etrade.db` |

Practice is at `/etrade/practice/`, with a login of its own. It knows only E*TRADE's sandbox, which
answers with made-up accounts and made-up orders, whatever it is asked.

## History

While somebody is logged in, it writes down the value of each account about every five minutes.
E*TRADE does not say what an account was worth before that. It does say what happened in the last two
years, so money that was moved in or out counts as neither a gain nor a loss.

## Advice

`src/etrade/advice.rs` has rules about risk, dates and taxes. None of them says where a price goes: in
our own replay of 2021 to 2026 no signal for stocks beat equal shares.

## Change it

    cargo test --offline --locked --target-dir target
    ./build-image.sh

The tests need no key and talk to a made-up E*TRADE. CI does not run them yet, so run them here. The
second command builds the image for the cluster into `target/image`, and starts nothing but a registry
that lives for a second.

It answers only requests with the password of the gate in front of it. The gate lets the owner in, and
takes the trading server's API key and the dashboard's cookie out of each request before it gets here.
The gate, the way of the key and the rest of the setup are in the owner's private cluster repository,
folder `infra/quant-etrade`.

## If it says

| It says | Then |
| --- | --- |
| does not accept the key | The key and the secret are swapped, belong to the other of the two places, or E*TRADE has not switched them on yet |
| does not accept this code | Start again |
| cannot be shown now | E*TRADE answers for the other accounts, but not for this one. Its error code is in E*TRADE's API description |
| in a form that this page cannot read | E*TRADE's answers differ from its description. The program's log names the place, without what was there |
| did not say whether it took the order | Look at the waiting orders and the positions first. The order can be there |
