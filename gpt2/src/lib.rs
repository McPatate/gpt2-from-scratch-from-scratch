#[derive(Debug, thiserror::Error)]
pub enum Gpt2Error {}

pub struct Gpt2Config {
    pub block_size: usize,
    pub vocab_size: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_embed: usize,
}

pub struct Gpt2 {
    config: Gpt2Config,
}

impl Gpt2 {
    pub fn new(config: Gpt2Config) -> Self {
        Self { config }
    }
}
