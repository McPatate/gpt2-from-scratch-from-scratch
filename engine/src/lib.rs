use std::sync::Arc;

pub struct Tensor(Arc<TensorImpl>);

pub struct TensorImpl {
    pub buffer: Buffer,
    pub dtype: DType,
    pub layout: Layout,
}

pub struct Buffer {
    pub data: Vec<u8>,
}

pub struct Layout {
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
}

pub enum DType {
    F32,
}
