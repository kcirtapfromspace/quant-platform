# E*TRADE on the quant dashboard

The owner's accounts at E*TRADE, for the overview of the dashboard: what is in them, what they are and
were worth, their risk, what needs a decision, and orders. The accounts stay there without a login at
E*TRADE, at the prices of today. Only orders and new data need one. The dashboard shows it
(`../frontend/src/components/Etrade.tsx`), and this small program answers at `/etrade/` on the same
address, behind the same login. It is a program of its own because it has the key: the trading
programs in `../quant-rs` do not build, use or contain it.

## Orders

An order needs a person twice. First `orders/preview` asks E*TRADE what it would do. Then
`orders/send` takes only the number of that preview, and sends exactly that order: once, and within
three minutes. Before an order goes out, the account is read again and checked again, and its other
previews are dropped. After an unclear answer nothing is sent again, and for a minute nothing new. No
strategy is connected to this, and none may be.

A stop counts for the shares that it sells. The rest of a holding is shown as without a stop.

It can sell or buy back what is held, set a stop for it, buy stocks and funds with the account's own
cash, and cancel a waiting order. It does not sell short, open options or borrow.

| Setting | |
| --- | --- |
| `REAL_ORDERS` | `on` sends orders to the real accounts. With anything else they end with the preview |
| `LARGEST_BUY` | The most dollars that one order may buy for. 1000 when missing |
| `/key` | The files `key` and `secret` of E*TRADE's production key |
| `/practice` | The same of the sandbox key. Without it there is no practice |
| `/history` | A folder that stays, for `etrade.db` |
| `PRICES` | Where to ask what stocks cost: `/api/v1/market/past` of `quant-api`, or something that passes the question on. Without it the accounts keep the prices of the last login, and the graph has only what was written down |

Practice is at `/etrade/practice/`, with a login of its own. It knows only E*TRADE's sandbox, which
answers with made-up accounts and made-up orders, whatever it is asked.

## History

While somebody is logged in, it writes down the value of each account about every five minutes, and
keeps the accounts as E*TRADE shows them. The rest is worked out (`src/etrade/past.rs`):

- **After the login** the accounts stay as they were, at the prices of each hour.
- **Before the first login** it goes back from what is in an account now and undoes what happened, one
  entry of E*TRADE's list after the other. The list has two years. The prices of those days are for
  the shares of today, so a split changes nothing.

The line ends where something is not certain: an entry that it does not understand, an option or a
bond, shares without a purchase, or a day without a price. It never guesses. The next login brings the
entries of the time in between, and the line for that time is worked out again with them.

Money that was moved in or out counts as neither a gain nor a loss, also not for the risk: how far an
account is below its best day, its largest fall, and how much it swings.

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
