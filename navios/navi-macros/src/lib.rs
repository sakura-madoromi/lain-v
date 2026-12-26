//! Zero-dependency procedural macro providing `#[navi_sdk::main]` (also usable as `#[navi::main]`).
//!
//! Supported forms:
//! - `#[navi_sdk::main] async fn main() -> i32 { ... }`
//! - `#[navi_sdk::main] async fn main() { ... }`
//! - `#[navi_sdk::main] fn main() -> i32 { ... }`
//! - `#[navi_sdk::main] fn main() { ... }`
//! - `#[navi_sdk::main(future_bytes = 8192, stack = 16384)] async fn main() -> i32 { ... }`
//! - `#[navi::main(crate = navi)] async fn main() -> i32 { ... }`

extern crate proc_macro;

use proc_macro::{Delimiter, Group, Ident, Span, TokenStream, TokenTree};

const DEFAULT_FUTURE_BYTES: usize = 4096;
const DEFAULT_MIN_STACK: u32 = 8192;

struct MacroConfig {
    future_bytes: usize,
    min_stack: u32,
    crate_path: String,
}

impl Default for MacroConfig {
    fn default() -> Self {
        Self {
            future_bytes: DEFAULT_FUTURE_BYTES,
            min_stack: DEFAULT_MIN_STACK,
            crate_path: String::from("::navi_sdk"),
        }
    }
}

fn compile_error(msg: &str) -> TokenStream {
    let escaped = msg.replace('\\', "\\\\").replace('"', "\\\"");
    format!("compile_error!(\"{escaped}\");")
        .parse()
        .expect("valid compile_error! tokens")
}

fn parse_config(attr: TokenStream) -> Result<MacroConfig, String> {
    let mut cfg = MacroConfig::default();
    let tokens: Vec<TokenTree> = attr.into_iter().collect();
    let mut i = 0;

    while i < tokens.len() {
        let key = match &tokens[i] {
            TokenTree::Ident(id) => id.to_string(),
            other => {
                return Err(format!(
                    "#[navi_sdk::main] expected option name (future_bytes, stack, crate), found `{other}`"
                ));
            }
        };
        i += 1;

        match tokens.get(i) {
            Some(TokenTree::Punct(p)) if p.as_char() == '=' => i += 1,
            _ => {
                return Err(format!(
                    "#[navi_sdk::main] expected `=` after option `{key}`"
                ));
            }
        }

        match key.as_str() {
            "future_bytes" => {
                let val_str = match tokens.get(i) {
                    Some(TokenTree::Literal(lit)) => lit.to_string(),
                    _ => {
                        return Err(
                            "#[navi_sdk::main] `future_bytes` expects an integer literal (e.g. `future_bytes = 8192`)"
                                .into(),
                        );
                    }
                };
                let cleaned = val_str.replace('_', "");
                let parsed: usize = cleaned.parse().map_err(|_| {
                    format!("#[navi_sdk::main] invalid `future_bytes` integer: `{val_str}`")
                })?;
                if parsed == 0 {
                    return Err("#[navi_sdk::main] `future_bytes` must be > 0".into());
                }
                cfg.future_bytes = parsed;
                i += 1;
            }
            "stack" => {
                let val_str = match tokens.get(i) {
                    Some(TokenTree::Literal(lit)) => lit.to_string(),
                    _ => {
                        return Err(
                            "#[navi_sdk::main] `stack` expects an integer literal (e.g. `stack = 16384`)"
                                .into(),
                        );
                    }
                };
                let cleaned = val_str.replace('_', "");
                let parsed: u32 = cleaned.parse().map_err(|_| {
                    format!("#[navi_sdk::main] invalid `stack` integer: `{val_str}`")
                })?;
                cfg.min_stack = parsed;
                i += 1;
            }
            "crate" => {
                let mut path = String::new();
                while i < tokens.len() {
                    match &tokens[i] {
                        TokenTree::Punct(p) if p.as_char() == ',' => break,
                        TokenTree::Punct(p) if p.as_char() == ':' => {
                            path.push(':');
                            i += 1;
                        }
                        TokenTree::Ident(id) => {
                            path.push_str(&id.to_string());
                            i += 1;
                        }
                        other => {
                            return Err(format!(
                                "#[navi_sdk::main] invalid token `{other}` in `crate = ...` path"
                            ));
                        }
                    }
                }
                if path.is_empty() {
                    return Err("#[navi_sdk::main] `crate` option requires a module path".into());
                }
                cfg.crate_path = path;
            }
            other => {
                return Err(format!(
                    "#[navi_sdk::main] unknown option `{other}` (expected `future_bytes`, `stack`, or `crate`)"
                ));
            }
        }

        if let Some(TokenTree::Punct(p)) = tokens.get(i) {
            if p.as_char() == ',' {
                i += 1;
                continue;
            }
        }
        if i < tokens.len() {
            return Err("#[navi_sdk::main] expected `,` between options".into());
        }
    }

    Ok(cfg)
}

/// Entry-point attribute macro for NAVI OS user applications.
///
/// Transforms an `async fn main() -> T` or `fn main() -> T` (where `T: Termination`,
/// including `()`, `i32`, `Result<(), i32>`, and `Result<i32, i32>`) into a NAVI ABI
/// `_start` entry point placed in `.text.entry` alongside a `.rodata.navi_header` descriptor.
#[proc_macro_attribute]
pub fn main(attr: TokenStream, item: TokenStream) -> TokenStream {
    let cfg = match parse_config(attr) {
        Ok(c) => c,
        Err(e) => return compile_error(&e),
    };

    let tokens: Vec<TokenTree> = item.into_iter().collect();
    let mut i = 0;

    // 1. Collect outer attributes (`#[...]`) to keep on the user's implementation function.
    let mut outer_attrs: Vec<TokenTree> = Vec::new();
    while i + 1 < tokens.len() {
        let is_hash = matches!(&tokens[i], TokenTree::Punct(p) if p.as_char() == '#');
        let is_bracket =
            matches!(&tokens[i + 1], TokenTree::Group(g) if g.delimiter() == Delimiter::Bracket);
        if is_hash && is_bracket {
            outer_attrs.push(tokens[i].clone());
            outer_attrs.push(tokens[i + 1].clone());
            i += 2;
        } else {
            break;
        }
    }

    // 2. Skip optional visibility (`pub`, `pub(crate)`, etc.).
    if let Some(TokenTree::Ident(id)) = tokens.get(i) {
        if id.to_string() == "pub" {
            i += 1;
            if matches!(tokens.get(i), Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Parenthesis)
            {
                i += 1;
            }
        }
    }

    // 3. Check qualifiers (`async`, reject `const`/`unsafe`/`extern`).
    let mut is_async = false;
    while let Some(TokenTree::Ident(id)) = tokens.get(i) {
        match id.to_string().as_str() {
            "async" => {
                is_async = true;
                i += 1;
            }
            "fn" => break,
            "const" | "unsafe" | "extern" => {
                return compile_error(&format!(
                    "#[navi_sdk::main] does not support `{id} fn`; use `async fn main()` or `fn main()`"
                ));
            }
            other => {
                return compile_error(&format!(
                    "#[navi_sdk::main] unexpected token `{other}` before `fn`"
                ));
            }
        }
    }

    // 4. Expect `fn`.
    match tokens.get(i) {
        Some(TokenTree::Ident(id)) if id.to_string() == "fn" => i += 1,
        _ => return compile_error("#[navi_sdk::main] can only be applied to a function"),
    }

    // 5. Function name.
    match tokens.get(i) {
        Some(TokenTree::Ident(_)) => i += 1,
        _ => return compile_error("#[navi_sdk::main] expected function name after `fn`"),
    }

    // 6. Reject generic parameters `<...>`.
    if matches!(tokens.get(i), Some(TokenTree::Punct(p)) if p.as_char() == '<') {
        return compile_error("#[navi_sdk::main] function cannot have generic parameters");
    }

    // 7. Parameter list `()` — must be empty.
    match tokens.get(i) {
        Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Parenthesis => {
            if g.stream().into_iter().next().is_some() {
                return compile_error(
                    "#[navi_sdk::main] function must take no parameters (use `navi_sdk::process::args()` for CLI arguments)",
                );
            }
            i += 1;
        }
        _ => return compile_error("#[navi_sdk::main] expected parameter list `()`"),
    }

    // 8. Everything up to the final `{ ... }` body is the return type (and any `where` clause, though rejected above).
    if i >= tokens.len() {
        return compile_error("#[navi_sdk::main] expected function body `{ ... }`");
    }
    let body_idx = tokens.len() - 1;
    let body_tree = match &tokens[body_idx] {
        TokenTree::Group(g) if g.delimiter() == Delimiter::Brace => tokens[body_idx].clone(),
        _ => return compile_error("#[navi_sdk::main] expected function body `{ ... }`"),
    };
    let ret_tokens = &tokens[i..body_idx];

    // Reconstruct the renamed user function preserving original spans in return type & body!
    let mut inner_fn = TokenStream::new();
    inner_fn.extend(outer_attrs);
    inner_fn.extend("#[inline(always)]".parse::<TokenStream>().unwrap());
    if is_async {
        inner_fn.extend([TokenTree::Ident(Ident::new("async", Span::call_site()))]);
    }
    inner_fn.extend([
        TokenTree::Ident(Ident::new("fn", Span::call_site())),
        TokenTree::Ident(Ident::new("__navi_user_main", Span::call_site())),
        TokenTree::Group(Group::new(Delimiter::Parenthesis, TokenStream::new())),
    ]);
    inner_fn.extend(ret_tokens.iter().cloned());
    inner_fn.extend([body_tree]);

    let krate = &cfg.crate_path;
    let min_stack = cfg.min_stack;
    let future_bytes = cfg.future_bytes;

    let wrapper_src = if is_async {
        format!(
            r#"
            #[used]
            #[unsafe(link_section = ".rodata.navi_header")]
            static __NAVI_APP_HEADER: {krate}::abi::NaviAppHeader =
                {krate}::abi::NaviAppHeader::new({min_stack});

            static __NAVI_APP_RUNNER: {krate}::__private::AsyncAppRunner<{future_bytes}> =
                {krate}::__private::AsyncAppRunner::new();

            #[unsafe(no_mangle)]
            #[unsafe(link_section = ".text.entry")]
            pub extern "C" fn _start(
                cmd: u32,
                arg0: usize,
                arg1: usize,
                out: *mut {krate}::abi::PollOutcome,
            ) -> i32 {{
                unsafe {{
                    __NAVI_APP_RUNNER.dispatch(cmd, arg0, arg1, out, || __navi_user_main())
                }}
            }}
            "#
        )
    } else {
        format!(
            r#"
            #[used]
            #[unsafe(link_section = ".rodata.navi_header")]
            static __NAVI_APP_HEADER: {krate}::abi::NaviAppHeader =
                {krate}::abi::NaviAppHeader::new({min_stack});

            static __NAVI_APP_RUNNER: {krate}::__private::SyncAppRunner =
                {krate}::__private::SyncAppRunner::new();

            #[unsafe(no_mangle)]
            #[unsafe(link_section = ".text.entry")]
            pub extern "C" fn _start(
                cmd: u32,
                arg0: usize,
                arg1: usize,
                out: *mut {krate}::abi::PollOutcome,
            ) -> i32 {{
                unsafe {{
                    __NAVI_APP_RUNNER.dispatch(cmd, arg0, arg1, out, __navi_user_main)
                }}
            }}
            "#
        )
    };

    let mut out = inner_fn;
    out.extend(wrapper_src.parse::<TokenStream>().expect("valid wrapper tokens"));
    out
}
