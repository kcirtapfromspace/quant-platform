# Build the static ARM64 binary outside the runtime image. Only the
# executable and the trusted certificate bundle are in the build context.
FROM scratch
COPY --chmod=0444 ca-certificates.crt /ca-certificates.crt
ENV SSL_CERT_FILE=/ca-certificates.crt
COPY --chmod=0555 crypto-egress /crypto-egress
USER 65532:65532
ENTRYPOINT ["/crypto-egress"]
