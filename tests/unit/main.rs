#![allow(clippy::cast_precision_loss)]
#![allow(clippy::float_cmp)]
#![allow(clippy::many_single_char_names)]
#![allow(clippy::too_many_lines)]

#[cfg(feature = "cli")]
mod cli;
mod components;
mod io;
mod opac;
mod utils;
