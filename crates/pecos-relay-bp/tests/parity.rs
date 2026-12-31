use ndarray::{arr1, arr2};
use pecos_relay_bp::{MinSumBpDecoder, MinSumConfig, RelayBpDecoder, RelayConfig};

#[test]
fn direct_parity_and_untouched() {
    let matrix = arr2(&[[1, 0], [1, 0], [0, 1], [0, 0]]);
    let mut relay =
        RelayBpDecoder::new(&matrix.view(), &[0.1, 0.1], &RelayConfig::default()).unwrap();
    let mut minsum =
        MinSumBpDecoder::new(&matrix.view(), &MinSumConfig::new(vec![0.1, 0.1])).unwrap();
    for (syndrome, message) in [
        ([1, 0, 0, 0], "must have even parity"),
        ([0, 0, 0, 1], "detector 3 fired"),
    ] {
        assert!(
            relay
                .decode(&arr1(&syndrome).view())
                .unwrap_err()
                .to_string()
                .contains(message)
        );
        assert!(
            minsum
                .decode(&arr1(&syndrome).view())
                .unwrap_err()
                .to_string()
                .contains(message)
        );
    }
}
