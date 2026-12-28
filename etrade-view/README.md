# E*TRADE on the quant dashboard

A small program that shows the owner's real brokerage accounts at E*TRADE: value, cash and positions.
It runs in the cluster at `/etrade/` on the dashboard's address, behind the dashboard's login. It is
a program of its own: the trading programs in `../quant-rs`, the dashboard and their images do not
build, use or contain it.

It cannot trade. It sends only GET requests, to seven pages at `api.etrade.com`, and none of them
previews, places, changes or cancels an order. There is no setting for another address. Only this
program sets that limit: E*TRADE documents no key that can only look.

The menu of the dashboard has a link to it, and `quant-login` sends `/etrade/` here
(`../k8s/hypothesis-validation/quant-login.yaml`). The rest of its setup, with the gate in front of
it and the way of the key, is in the owner's private cluster repository, folder `infra/quant-etrade`.

## What must stay so

Section 4.9 of E*TRADE's API Developer License Agreement does not allow orders that a program
generates, and wants a person's own instruction for each order. So this only looks, and no strategy
may be connected to it. Whoever uses this with a key of their own should read that agreement first.

## Change it

    cargo test --offline --locked --target-dir target
    ./build-image.sh

The tests need no key and talk to a made-up E*TRADE. CI does not run them yet, so run them here. The second command builds the image for the
cluster into `target/image`, and starts nothing but a registry that lives for a second.

It answers only requests with the password of the gate in front of it. The gate lets the owner in, and
takes the trading server's API key and the dashboard's cookie out of each request before it gets here.

## If it says

| It says | Then |
| --- | --- |
| does not accept the key | The key and the secret are swapped, belong to the sandbox, or E*TRADE has not switched them on yet |
| does not accept this code | Start again |
| This account cannot be shown now | E*TRADE answers for the other accounts, but not for this one. Its error code is in E*TRADE's API description |
| in a form that this page cannot read | E*TRADE's answers differ from its description. The program's log names the place, without what was there |
