use pecos_decoder_core::errors::check_unflippable_detectors;

#[test]
fn reports_first_and_count_without_requiring_full_width() {
    let error = check_unflippable_detectors(&[0, 2, 5], &[2, 0, 1], |v| v != 0).unwrap_err();
    assert!(error.to_string().contains("detector 0 fired"));
    assert!(error.to_string().contains("2 unflippable detectors fired"));
    assert!(error.to_string().contains("different model"));
    assert!(
        error
            .to_string()
            .contains("no error mechanism in the decoder's model can flip it")
    );
    assert!(check_unflippable_detectors(&[2, 5], &[1], |v| v != 0).is_ok());
    assert!(check_unflippable_detectors(&[0], &[2], |v| v == 1).is_ok());
    assert!(
        check_unflippable_detectors(&[], &[1, 2, 255], |_| panic!(
            "empty support must do no per-shot work"
        ))
        .is_ok()
    );
}
