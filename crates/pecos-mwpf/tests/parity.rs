fn with_timeout(test: impl FnOnce() + Send + 'static) {
    let (send, receive) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        test();
        let _ = send.send(());
    });
    receive
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("decoder failed or timed out");
}

use pecos_mwpf::{MwpfConfig, MwpfDecoder};

#[test]
fn parity_nonzero_and_untouched() {
    with_timeout(|| {
        let mut decoder = MwpfDecoder::from_dem(
            "error(0.1) D0 D1 L0\nerror(0.1) D2\ndetector D3",
            MwpfConfig::default(),
        )
        .unwrap();
        for byte in [1, 2, 255] {
            assert!(
                decoder
                    .decode_syndrome(&[byte, 0, 0, 0])
                    .unwrap_err()
                    .to_string()
                    .contains("must have even parity")
            );
        }
        assert!(
            decoder
                .decode_syndrome(&[0, 0, 0, 1])
                .unwrap_err()
                .to_string()
                .contains("detector 3 fired but no error mechanism in the decoder's model")
        );
    });
}
