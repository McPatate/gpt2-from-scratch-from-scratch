use engine::nn::{LayerNorm, Linear};
use engine::{Tensor, TensorError};
use serde::{Deserialize, Deserializer};
use std::collections::HashMap;
use std::fmt::Display;
use tokio::fs::File;
use tokio::io::AsyncReadExt;

#[derive(Debug)]
pub enum Gpt2Error {
    HeaderDeserialization(serde_json::Error),
    InvalidSafetensorsHeader,
    Io(std::io::Error),
    SafetensorsHeaderTooSmall,
    Tensor(engine::TensorError),
}

impl From<serde_json::Error> for Gpt2Error {
    fn from(error: serde_json::Error) -> Self {
        Gpt2Error::HeaderDeserialization(error)
    }
}

impl From<std::io::Error> for Gpt2Error {
    fn from(error: std::io::Error) -> Self {
        Gpt2Error::Io(error)
    }
}

impl From<TensorError> for Gpt2Error {
    fn from(error: TensorError) -> Self {
        Gpt2Error::Tensor(error)
    }
}

impl Display for Gpt2Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Gpt2Error::HeaderDeserialization(error) => {
                write!(f, "header deserialization error: {}", error)
            }
            Gpt2Error::InvalidSafetensorsHeader => write!(f, "invalid safetensors header"),
            Gpt2Error::Io(error) => write!(f, "Io error: {}", error),
            Gpt2Error::SafetensorsHeaderTooSmall => write!(
                f,
                "Cannot parse safetensor model weights because header length is too small"
            ),
            Gpt2Error::Tensor(error) => write!(f, "tensor error: {}", error),
        }
    }
}

pub struct Gpt2Config {
    pub block_size: usize,
    pub vocab_size: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_embed: usize,
}

struct Block {
    ln_1: LayerNorm,
    attn: (), // Attention module placeholder
    ln_2: LayerNorm,
    mlp: (), // MLP module placeholder
}

impl Block {
    pub fn new(config: Gpt2Config) -> Self {
        Self {
            ln_1: LayerNorm {
                weight: Tensor::from_vec(vec![], vec![]).unwrap(),
                bias: None,
                eps: 1e-5,
            },
            attn: (),
            ln_2: LayerNorm {
                weight: Tensor::from_vec(vec![], vec![]).unwrap(),
                bias: None,
                eps: 1e-5,
            },
            mlp: (),
        }
    }

    pub fn forward(&self, input: &Tensor<f32>) -> Tensor<f32> {
        todo!("Block forward pass not implemented")
    }
}

pub struct Gpt2 {
    config: Gpt2Config,
    wte: Tensor<f32>,
    wpe: Tensor<f32>,
    h: Vec<Block>,
    ln_f: LayerNorm,
    lm_head: Linear,
}

// Number of bytes used to encode the length of the safetensors header.
const N_LEN: usize = size_of::<u64>();

#[derive(Deserialize)]
struct TensorInfo {
    data_offsets: (usize, usize),
    dtype: String, // Dtype enum?
    shape: Vec<usize>,
}

#[derive(Deserialize)]
struct MetadataDeserHelper {
    tensors: HashMap<String, TensorInfo>,
}

struct Metadata {
    tensors: Vec<TensorInfo>,
    index_map: HashMap<String, usize>,
}

impl Metadata {
    pub fn get_tensor_data() {}
}

impl From<MetadataDeserHelper> for Metadata {
    fn from(helper: MetadataDeserHelper) -> Self {
        let mut index_map = HashMap::new();
        let mut tensors: Vec<_> = helper.tensors.into_iter().collect();
        tensors.sort_by(|(_, left), (_, right)| left.data_offsets.cmp(&right.data_offsets));
        let tensors = tensors
            .into_iter()
            .enumerate()
            .map(|(i, (name, info))| {
                index_map.insert(name, i);
                info
            })
            .collect();
        Self { tensors, index_map }
    }
}

impl<'de> Deserialize<'de> for Metadata {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let hashdata = MetadataDeserHelper::deserialize(deserializer)?;

        let metadata: Metadata = hashdata.into();
        Ok(metadata)
    }
}

// TODO: properly load config.json file?
async fn load_config() -> Result<Gpt2Config, Gpt2Error> {
    Ok(Gpt2Config {
        block_size: 1024,
        vocab_size: 50257,
        n_layer: 12,
        n_head: 12,
        n_embed: 768,
    })
}

async fn load_weights(filename: &str) -> Result<Gpt2, Gpt2Error> {
    let mut file_handle = File::open(filename).await?;

    let mut header_size_buf = [0u8; N_LEN];
    let header_size = file_handle.read_exact(&mut header_size_buf).await?;

    let mut header_buf = vec![0u8; header_size];
    file_handle.read_exact(&mut header_buf).await?;

    let header_str =
        std::str::from_utf8(&header_buf).map_err(|_| Gpt2Error::InvalidSafetensorsHeader)?;
    let metadata: Metadata = serde_json::from_str(header_str)?;

    let config = load_config().await?;
    Ok(Gpt2 {
        config,
        wte: Tensor::from_vec(vec![], vec![])?,
        wpe: Tensor::from_vec(vec![], vec![])?,
        h: vec![],
        ln_f: LayerNorm {
            weight: Tensor::from_vec(vec![], vec![])?,
            bias: None,
            eps: 1e-5,
        },
        lm_head: Linear {
            weight: Tensor::from_vec(vec![], vec![])?,
            bias: None,
        },
    })
}
