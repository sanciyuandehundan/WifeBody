//! Gated delta-rule update for one Zonos3 recurrent head.
//! Each column is an independent reduction in increasing key order.

pub(crate) struct DeltaHead<'a> {
    pub query: &'a [f32],
    pub key: &'a [f32],
    pub value: &'a [f32],
    pub query_norm: f32,
    pub key_norm: f32,
    pub scale: f32,
    pub decay: f32,
    pub beta: f32,
}

impl DeltaHead<'_> {
    pub(crate) fn advance(&self, state: &mut [f32], output: &mut [f32]) {
        let width = self.key.len();
        assert_eq!(self.query.len(), width);
        assert_eq!(self.value.len(), width);
        assert_eq!(output.len(), width);
        assert_eq!(state.len(), width.checked_mul(width).unwrap());
        #[cfg(target_arch = "x86_64")]
        if width % 32 == 0 && super::has_avx2_fma() {
            // SAFETY: complete 32-column tiles in every checked row.
            unsafe { self.columns(state, output) }
            return;
        }
        self.scalar(state, output);
    }

    fn scalar(&self, state: &mut [f32], output: &mut [f32]) {
        let width = self.key.len();
        for j in 0..width {
            let mut memory = 0.0;
            for i in 0..width {
                let key = self.key[i] * self.key_norm;
                let v = &mut state[i * width + j];
                *v *= self.decay;
                memory += *v * key;
            }
            let delta = (self.value[j] - memory) * self.beta;
            let mut sum = 0.0;
            for i in 0..width {
                let key = self.key[i] * self.key_norm;
                let query = self.query[i] * self.query_norm * self.scale;
                let v = &mut state[i * width + j];
                *v += key * delta;
                sum += *v * query;
            }
            output[j] = sum;
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn columns(&self, state: &mut [f32], output: &mut [f32]) {
        use std::arch::x86_64::*;
        let width = self.key.len();
        let decay = _mm256_set1_ps(self.decay);
        let beta = _mm256_set1_ps(self.beta);
        // Preserve separate multiplication and addition, including decay
        // before retrieval. Retain four value vectors across the full head.
        for start in (0..width).step_by(32) {
            let mut delta = [_mm256_setzero_ps(); 4];
            for (i, &k) in self.key.iter().enumerate() {
                let key = _mm256_set1_ps(k * self.key_norm);
                let row = state.as_mut_ptr().add(i * width + start);
                for (lane, memory) in delta.iter_mut().enumerate() {
                    let ptr = row.add(lane * 8);
                    let v = _mm256_mul_ps(_mm256_loadu_ps(ptr), decay);
                    _mm256_storeu_ps(ptr, v);
                    *memory = _mm256_add_ps(*memory, _mm256_mul_ps(v, key));
                }
            }
            for (lane, d) in delta.iter_mut().enumerate() {
                let v = _mm256_loadu_ps(self.value.as_ptr().add(start + lane * 8));
                *d = _mm256_mul_ps(_mm256_sub_ps(v, *d), beta);
            }
            let mut sums = [_mm256_setzero_ps(); 4];
            for (i, (&k, &q)) in self.key.iter().zip(self.query).enumerate() {
                let key = _mm256_set1_ps(k * self.key_norm);
                let query = _mm256_set1_ps(q * self.query_norm * self.scale);
                let row = state.as_mut_ptr().add(i * width + start);
                for lane in 0..4 {
                    let ptr = row.add(lane * 8);
                    let v = _mm256_add_ps(_mm256_loadu_ps(ptr), _mm256_mul_ps(key, delta[lane]));
                    _mm256_storeu_ps(ptr, v);
                    sums[lane] = _mm256_add_ps(sums[lane], _mm256_mul_ps(v, query));
                }
            }
            for (lane, &v) in sums.iter().enumerate() {
                _mm256_storeu_ps(output.as_mut_ptr().add(start + lane * 8), v);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::DeltaHead;
    use crate::cpu_simd::tests::inputs;

    #[test]
    fn recurrent_columns_keep_each_intermediate_state() {
        for width in [17, 32, 64, 128] {
            let mut expected = inputs(width * width);
            let mut actual = expected.clone();
            let qkv = inputs(3 * width + 19);
            for t in 0..19 {
                let head = DeltaHead {
                    query: &qkv[t..t + width],
                    key: &qkv[t + width..t + 2 * width],
                    value: &qkv[t + 2 * width..t + 3 * width],
                    key_norm: 0.092,
                    query_norm: 0.127,
                    scale: 1.0 / (width as f32).sqrt(),
                    decay: 0.97,
                    beta: 0.37,
                };
                let mut a = vec![0.0; width];
                let mut b = vec![f32::NAN; width];
                head.scalar(&mut expected, &mut a);
                head.advance(&mut actual, &mut b);
                assert!(a.iter().map(|x| x.to_bits()).eq(b.iter().map(|x| x.to_bits())));
                assert!(expected.iter().map(|x| x.to_bits()).eq(actual.iter().map(|x| x.to_bits())));
            }
        }
    }
}
