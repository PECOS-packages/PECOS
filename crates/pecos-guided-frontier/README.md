# pecos-guided-frontier

A native PECOS `ObservableDecoder` implementing Anthony Leverrier’s [Guided Frontier](https://arxiv.org/pdf/2612.15295). Construct a decoder from a full, flattened detector error model. Automatic sector inference and explicit helper detector IDs are supported. The decoder returns a multiword observable mask and reuses its compiled model between shots.

Use `decode_obs` for the PECOS trait interface or `decode_detailed` to inspect fast BP, frontier, widened and unconditioned search outcomes. A nonconvergent shot returns `DecoderError::DecodingFailed` through the trait.
