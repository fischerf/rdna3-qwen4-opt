Public headers of llama.cpp release b13502 (https://github.com/ggml-org/llama.cpp, MIT, see LICENSE),
unchanged. The server uses them only for types and declarations: mtmd.dll / llama.dll / ggml.dll of the
same release are loaded at runtime (vision encoder), nothing is linked. Update them together with the
llama.cpp build in the package.
