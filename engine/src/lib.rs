use std::{cell::UnsafeCell, fmt::Display, marker::PhantomData, ops::Add, sync::Arc};

pub mod nn;

#[derive(Debug)]
pub enum TensorError {
    InvalidDims(usize),
    ShapeMismatch,
    ShapeOverflow,
}

impl Display for TensorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TensorError::InvalidDims(d) => write!(f, "Invalid number of dimensions: {}", d),
            TensorError::ShapeMismatch => write!(f, "Shape mismatch"),
            TensorError::ShapeOverflow => write!(f, "Shape overflow"),
        }
    }
}

pub struct Tensor<D: DType> {
    layout: Layout,
    storage: Arc<UnsafeCell<Storage<D>>>,
    dtype: PhantomData<D>,
}

impl Add for Tensor<f32> {
    type Output = Result<Self, TensorError>;

    fn add(self, rhs: Self) -> Self::Output {
        self.try_add(&rhs)
    }
}

pub enum Storage<D: DType> {
    Cpu(CpuStorage<D>),
    // Metal(MetalStorage<D>),
}

pub struct CpuStorage<D: DType> {
    data: Vec<D>,
}

// pub struct MetalStorage<D: DType> {
//     // MTLBuffer
//     dtype: PhantomData<D>,
// }

pub trait DType {}

impl DType for f32 {}

impl DType for i32 {}

fn num_elements(shape: &[usize]) -> Result<usize, TensorError> {
    shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d).ok_or(TensorError::ShapeOverflow)
    })
}

impl<D: DType> Tensor<D> {
    pub fn from_vec(array: Vec<D>, shape: Vec<usize>) -> Result<Self, TensorError> {
        if array.len() != num_elements(&shape)? {
            return Err(TensorError::ShapeMismatch);
        }

        Ok(Self {
            storage: Arc::new(UnsafeCell::new(Storage::Cpu(CpuStorage { data: array }))),
            layout: Layout::from(shape),
            dtype: PhantomData,
        })
    }

    /// SAFETY: The caller must ensure that the length of `array` matches the number of elements
    pub(crate) fn from_vec_unchecked(array: Vec<D>, shape: Vec<usize>) -> Self {
        Self {
            storage: Arc::new(UnsafeCell::new(Storage::Cpu(CpuStorage { data: array }))),
            layout: Layout::from(shape),
            dtype: PhantomData,
        }
    }

    pub fn data_slice(&self) -> &[D] {
        // SAFETY: read-only access through &self
        match unsafe { &*self.storage.get() } {
            Storage::Cpu(cpu_storage) => &cpu_storage.data,
            // Storage::Metal(_) => unimplemented!("Metal storage slice not implemented"),
        }
    }

    pub fn try_add(&self, rhs: &Self) -> Result<Self, TensorError>
    where
        D: Copy + Add<Output = D>,
    {
        if self.layout.shape != rhs.layout.shape {
            return Err(TensorError::ShapeMismatch);
        }

        let sa = self.data_slice();
        let sb = rhs.data_slice();

        debug_assert_eq!(sa.len(), sb.len());

        let len = sa.len();
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            out.push(sa[i] + sb[i]);
        }

        Tensor::from_vec(out, self.layout.shape.clone())
    }

    pub fn brodcast_add() -> Result<Self, TensorError>
    where
        D: Copy + Add<Output = D>,
    {
        todo!("Broadcast add not implemented")
    }
}

pub struct Layout {
    pub shape: Vec<usize>,
    pub strides: Vec<usize>,
    pub offset: usize,
}

impl From<Vec<usize>> for Layout {
    fn from(shape: Vec<usize>) -> Self {
        let mut strides = vec![1; shape.len()];
        for i in (0..shape.len() - 1).rev() {
            strides[i] = strides[i + 1] * shape[i + 1];
        }
        Self {
            shape,
            strides,
            offset: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{Layout, Tensor};

    #[test]
    fn test_layout_from_shape() {
        let layout = Layout::from(vec![2, 3, 4]);
        assert_eq!(layout.shape, vec![2, 3, 4]);
        assert_eq!(layout.strides, vec![12, 4, 1]);
    }

    #[test]
    fn test_create_tensor() {
        let t =
            Tensor::from_vec(vec![1, 2, 3, 4, 5, 6], vec![2, 3]).expect("Failed to create tensor");
        assert_eq!(t.layout.shape, vec![2, 3]);
        assert_eq!(t.layout.strides, vec![3, 1]);
        let t_mismatch = Tensor::from_vec(vec![1, 2, 3, 4, 5], vec![2, 3]);
        assert!(matches!(t_mismatch, Err(crate::TensorError::ShapeMismatch)));
    }
}
