# Kairo

<!-- product-intro-video -->
<a href="https://github.com/awdemos/kairo/releases/download/intro-video/awdemos-kairo-intro.mp4?v=3"><img src="https://github.com/awdemos/kairo/releases/download/intro-video/awdemos-kairo-preview.gif?v=3" alt="Kairo intro video preview (click for full video with sound)" width="100%"></a>

<p align="center"><a href="https://github.com/awdemos/kairo/releases/download/intro-video/awdemos-kairo-intro.mp4?v=3">Watch or download the intro video with sound (MP4)</a> | <a href="https://github.com/awdemos/kairo/releases/download/intro-video/awdemos-kairo-poster.jpg?v=3">Poster image</a></p>
<!-- /product-intro-video -->


Kairo is a Rust workspace for running language model (LLM) agents: shared types, provider clients, model routing, ReAct-style agents, a workflow engine, an HTTP API, and a command-line binary.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE-MIT)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](./LICENSE-APACHE)
[![Rust](https://img.shields.io/badge/rust-1.81%2B-orange.svg)](https://www.rust-lang.org)

## What it does

The workspace is organised around a small set of responsibilities:

- **Provider clients** (`kairo-providers`): request/response adapters for LLM services, plus a registry that maps model identifiers to providers. The modules present in the tree are `openai.rs`, `anthropic.rs`, `gemini.rs`, and `registry.rs`.
- **Model routing** (`kairo-council`): a "council" scores candidate models and picks one for a task, so callers can ask for a capability rather than a specific model.
- **Agents** (`kairo-agents`): a ReAct loop (reason, then act by calling a tool, then observe the result and repeat) with a thought parser and a tool dispatcher.
- **Workflow execution** (`kairo-orchestrator`): runs multi-step tasks as a directed acyclic graph (DAG), resolving dependencies between steps before executing them.
- **Memory** (`kairo-memory`, `kairo-embeddings`): episodic memory (records of past interactions) and semantic memory (retrieved by vector similarity, using the embedding helpers).
- **Sandboxing** (`kairo-sandbox`, `kairo-connectors`): connector code runs inside a WebAssembly runtime with resource limits, so external service calls do not execute directly in the host process.
- **Telemetry** (`kairo-telemetry`): tracing spans, metrics, and OpenTelemetry export.
- **Interfaces** (`kairo-api`, `kairo-cli`, `kairo-edge`): an HTTP server, a command-line binary, and WebAssembly bindings for edge runtimes.

## Requirements

- Rust 1.81 or newer (the workspace sets `rust-version = "1.81"` and edition 2021).
- No API keys are needed to build or to run the test suite. Keys are only required when you actually call a provider.
- Docker is optional and only needed if you want a container image.

## Build

```bash
git clone https://github.com/awdemos/kairo
cd kairo
cargo build --release
```

The release binary is `kairo-cli`. To see the subcommands and flags that this build actually accepts:

```bash
cargo run --bin kairo-cli -- --help
```

There is also an example at `kairo-cli/examples/orchestrator_demo.rs`, which you can run with:

```bash
cargo run --example orchestrator_demo -p kairo-cli
```

## Configuration

Provider credentials and runtime settings are read from the environment. Check `kairo-core/src/config.rs` for the exact variable names and defaults your build expects, rather than relying on a list here.

## Repository layout

| Crate | Purpose |
|-------|---------|
| `kairo-core` | Shared types, traits, errors, model and task definitions |
| `kairo-macros` | Procedural macros |
| `kairo-telemetry` | Tracing, metrics, OpenTelemetry |
| `kairo-embeddings` | Vector math and embedding clients |
| `kairo-memory` | Episodic and semantic memory |
| `kairo-tools` | Tool registry and built-in tools |
| `kairo-providers` | LLM provider clients and model registry |
| `kairo-council` | Model scoring and routing |
| `kairo-agents` | ReAct loop, thought parsing, tool dispatch |
| `kairo-orchestrator` | DAG workflow engine and executor |
| `kairo-api` | HTTP server |
| `kairo-cli` | Command-line binary |
| `kairo-connectors` | External service connectors |
| `kairo-sandbox` | WebAssembly sandbox for connector code |
| `kairo-edge` | WebAssembly bindings for edge runtimes |
| `kairo-tests` | Integration tests |
| `xtask` | Task runner for repo-wide commands |

Dependencies between crates are declared in each crate's own `Cargo.toml`; that file is the authoritative source.

Other files worth knowing about: `AGENTS.md` holds contributor and agent guidance, `clippy.toml` and `rustfmt.toml` hold lint and formatting configuration, `Dockerfile` builds a container image, and `docs/superpowers/plans/` contains design and test-coverage planning documents.

## Docker

```bash
docker build -t kairo .
```

Read the `Dockerfile` for the entrypoint, exposed port, and default command before passing arguments to `docker run`.

## Development

```bash
# Tests
cargo test --workspace

# Formatting
cargo fmt --all

# Lints
cargo clippy --all-targets --all-features
```

The workspace also declares `criterion` for benchmarks and `proptest`, `mockall`, and `insta` for property, mock, and snapshot testing. Benchmark results depend heavily on your hardware and on provider latency, so treat any published numbers as environment-specific.

## A note on manifest metadata

The `repository`, `homepage`, and `documentation` fields in the root `Cargo.toml` point at `kairo-ai/kairo`, `kairo.ai`, and `docs.rs/kairo`. Those do not match this repository. Clone from `awdemos/kairo`.

## License

Dual-licensed under MIT or Apache-2.0. See [LICENSE-MIT](./LICENSE-MIT) and [LICENSE-APACHE](./LICENSE-APACHE).

## Contributing

1. Fork the repository and create a branch.
2. Make your changes, with tests where they apply.
3. Run `cargo fmt --all` and `cargo clippy --all-targets --all-features`.
4. Make sure `cargo test --workspace` passes.
5. Open a pull request describing the change.

For larger changes, open an issue first to discuss the design.
