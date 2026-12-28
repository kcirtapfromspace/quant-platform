//! A single route for public crypto traffic. CONNECT uses the destination
//! hostname. The gateway handles DNS and never terminates application TLS.

use reqwest::{redirect::Policy, Client, ClientBuilder, Proxy};

const GATEWAY: &str = "http://crypto-egress.quant-egress.svc.cluster.local:3128";

fn proxied(gateway: &str) -> reqwest::Result<ClientBuilder> {
    // An explicit proxy without a bypass list. Ignore system and environment
    // settings, including NO_PROXY=*. Refuse plaintext and redirects.
    Ok(Client::builder()
        .no_proxy()
        .https_only(true)
        .redirect(Policy::none())
        .proxy(Proxy::all(gateway)?))
}

/// Build a crypto HTTP client. No run-time switch can select a direct route.
/// The arguments let tests identify their own loopback-only mock servers.
pub fn client(_origins: &[&str]) -> reqwest::Result<ClientBuilder> {
    #[cfg(feature = "loopback-fixtures")]
    if fixture(_origins) {
        return Ok(Client::builder().no_proxy().redirect(Policy::none()));
    }
    proxied(GATEWAY)
}

#[cfg(feature = "loopback-fixtures")]
fn fixture(origins: &[&str]) -> bool {
    let Some(first) = origins.first().and_then(|s| reqwest::Url::parse(s).ok()) else {
        return false;
    };
    first.scheme() == "http"
        && first.host_str() == Some("127.0.0.1")
        && first.port().is_some()
        && origins.iter().all(|url| {
            reqwest::Url::parse(url).is_ok_and(|u| {
                u.origin() == first.origin() && u.username().is_empty() && u.password().is_none()
            })
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use tokio::{
        io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
        net::TcpListener,
        time::timeout,
    };

    #[tokio::test]
    async fn sends_only_the_connect_authority_even_if_proxy_refuses() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let gateway = format!("http://{}", listener.local_addr().unwrap());
        let client = proxied(&gateway)
            .unwrap()
            .timeout(Duration::from_secs(2))
            .build()
            .unwrap();
        let capture = tokio::spawn(async move {
            let (socket, _) = listener.accept().await.unwrap();
            let mut reader = BufReader::new(socket);
            let mut request = String::new();
            while !request.ends_with("\r\n\r\n") {
                assert_ne!(reader.read_line(&mut request).await.unwrap(), 0);
            }
            reader
                .get_mut()
                .write_all(b"HTTP/1.1 503 Unavailable\r\nContent-Length: 0\r\n\r\n")
                .await
                .unwrap();
            request
        });
        let result = client
            .post("https://arb1.arbitrum.io/rpc?token=hidden")
            .bearer_auth("hidden")
            .body("hidden")
            .send()
            .await;
        assert!(result.is_err());
        let request = timeout(Duration::from_secs(3), capture)
            .await
            .unwrap()
            .unwrap();
        assert!(request.starts_with("CONNECT arb1.arbitrum.io:443 HTTP/1.1\r\n"));
        assert!(!request.contains("hidden"));
    }

    #[tokio::test]
    async fn unavailable_gateway_never_connects_to_the_destination() {
        let destination = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = proxy.local_addr().unwrap();
        drop(proxy);
        let client = proxied(&format!("http://{addr}"))
            .unwrap()
            .timeout(Duration::from_millis(500))
            .build()
            .unwrap();
        for scheme in ["http", "https"] {
            let url = format!("{scheme}://{}/rpc", destination.local_addr().unwrap());
            assert!(client.get(url).send().await.is_err());
        }
        assert!(timeout(Duration::from_millis(100), destination.accept())
            .await
            .is_err());
    }

    #[cfg(feature = "loopback-fixtures")]
    #[test]
    fn cannot_mix_an_external_origin_with_a_fixture() {
        let local = "http://127.0.0.1:8765";
        assert!(fixture(&[local, "http://127.0.0.1:8765/chain"]));
        for other in [
            "http://127.0.0.1:8766",
            "http://127.0.0.1.evil.test:8765",
            "https://arb1.arbitrum.io/rpc",
            "http://127.0.0.1:8765@example.org/",
        ] {
            assert!(!fixture(&[local, other]));
        }
        assert!(!fixture(&[]));
    }
}
