use crate::Tensor;

pub struct LayerNorm {
    pub weight: Tensor<f32>,
    pub bias: Option<Tensor<f32>>,
    pub eps: f32,
}

impl LayerNorm {
    fn forward(&self, input: &Tensor<f32>) -> Tensor<f32> {
        todo!("LayerNorm forward pass not implemented")
    }
}

pub struct Linear {
    pub weight: Tensor<f32>,
    pub bias: Option<Tensor<f32>>,
}

impl Linear {
    fn forward(&self, input: &Tensor<f32>) -> Tensor<f32> {
        todo!("Linear forward pass not implemented")
    }
}

pub struct Mlp {
    pub c_fc: Linear,
    pub gelu: Gelu,
    pub c_proj: Linear,
}

impl Mlp {
    fn forward(&self, input: &Tensor<f32>) -> Tensor<f32> {
        todo!("MLP forward pass not implemented")
    }
}

pub struct Gelu {}

impl Gelu {
    fn forward(&self, input: &Tensor<f32>) -> Tensor<f32> {
        let input_slice = input.data_slice();
        let mut output_data = Vec::with_capacity(input_slice.len());
        let k_beta = (2.0 / std::f32::consts::PI).sqrt();
        for i in input_slice {
            let x = *i;
            let cube = 0.044715 * x * x * x;
            let gelu_x = 0.5 * x * (1.0 + (k_beta * (x + cube)).tanh());
            output_data.push(gelu_x);
        }

        assert!(output_data.len() == input_slice.len());

        Tensor::from_vec_unchecked(output_data, input.layout.shape.clone())
    }
}
