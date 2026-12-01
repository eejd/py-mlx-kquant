# Fork changes

The `local` branch carries MacPorts and MLX ABI compatibility changes on top of
asher/mlx-kquant. The MLX 0.32.5 compatibility change updates the build and
runtime ABI pin together; the existing odd-row quantization and matmul tests
exercise the compiled extension against that version.
