//! Island margin dilation, like Blender's bake Margin in "Extend" mode.
//!
//! Each pass, every unfilled texel that touches at least one filled texel (8-neighbourhood)
//! takes the average of its filled neighbours. Covered texels are never modified.

/// Grow the filled region of an interleaved 8-bit image by `margin` texels.
///
/// `pixels` holds `width * height * channels` bytes and `covered` one flag per texel.
/// Returns the grown coverage mask. Texels outside the margin are left untouched.
pub fn dilate(
    pixels: &mut [u8],
    channels: usize,
    covered: &[bool],
    width: usize,
    height: usize,
    margin: u32,
) -> Result<Vec<bool>, String> {
    let texels = width
        .checked_mul(height)
        .ok_or_else(|| "dilate: image dimensions overflow".to_string())?;
    if channels == 0 || channels > 8 {
        return Err(format!("dilate: unsupported channel count {channels}"));
    }
    if covered.len() != texels || texels.checked_mul(channels) != Some(pixels.len()) {
        return Err(format!(
            "dilate: buffer size mismatch ({} bytes, {} flags, {width}x{height}x{channels})",
            pixels.len(),
            covered.len()
        ));
    }
    let mut filled = covered.to_vec();
    if margin == 0 || texels == 0 {
        return Ok(filled);
    }

    // Texels that may be filled in the next pass: unfilled neighbours of filled texels.
    let mut frontier: Vec<usize> = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let i = y * width + x;
            if !filled[i] && has_filled_neighbour(&filled, width, height, x, y) {
                frontier.push(i);
            }
        }
    }

    let mut queued = vec![false; texels];
    let mut writes: Vec<(usize, [u8; 8])> = Vec::new();
    for _ in 0..margin {
        if frontier.is_empty() {
            break;
        }
        writes.clear();
        for &i in &frontier {
            let (x, y) = (i % width, i / width);
            let mut sum = [0u32; 8];
            let mut n = 0u32;
            for_each_neighbour(width, height, x, y, |j| {
                if filled[j] {
                    for (c, s) in sum.iter_mut().enumerate().take(channels) {
                        *s += u32::from(pixels[j * channels + c]);
                    }
                    n += 1;
                }
            });
            if n > 0 {
                let mut px = [0u8; 8];
                for c in 0..channels {
                    px[c] = ((sum[c] * 2 + n) / (n * 2)) as u8;
                }
                writes.push((i, px));
            }
        }
        // Apply after the whole pass so a pass only reads the previous pass's state.
        for &(i, px) in &writes {
            pixels[i * channels..(i + 1) * channels].copy_from_slice(&px[..channels]);
            filled[i] = true;
        }
        let mut next: Vec<usize> = Vec::new();
        for &(i, _) in &writes {
            let (x, y) = (i % width, i / width);
            for_each_neighbour(width, height, x, y, |j| {
                if !filled[j] && !queued[j] {
                    queued[j] = true;
                    next.push(j);
                }
            });
        }
        for &j in &next {
            queued[j] = false;
        }
        next.sort_unstable();
        frontier = next;
    }
    Ok(filled)
}

#[inline]
fn for_each_neighbour(width: usize, height: usize, x: usize, y: usize, mut f: impl FnMut(usize)) {
    let x0 = x.saturating_sub(1);
    let y0 = y.saturating_sub(1);
    let x1 = (x + 1).min(width - 1);
    let y1 = (y + 1).min(height - 1);
    for ny in y0..=y1 {
        for nx in x0..=x1 {
            if nx != x || ny != y {
                f(ny * width + nx);
            }
        }
    }
}

fn has_filled_neighbour(filled: &[bool], width: usize, height: usize, x: usize, y: usize) -> bool {
    let mut any = false;
    for_each_neighbour(width, height, x, y, |j| any |= filled[j]);
    any
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spreads_exactly_margin_pixels_and_keeps_covered_texels() {
        let (w, h) = (21usize, 21usize);
        let mut px = vec![0u8; w * h * 4];
        let mut cov = vec![false; w * h];
        let c = 10 * w + 10;
        cov[c] = true;
        px[c * 4..c * 4 + 4].copy_from_slice(&[200, 100, 50, 255]);
        let out = dilate(&mut px, 4, &cov, w, h, 3).expect("dilate");
        for y in 0..h {
            for x in 0..w {
                let cheb = (x as i32 - 10).abs().max((y as i32 - 10).abs());
                let i = y * w + x;
                assert_eq!(out[i], cheb <= 3, "mask at {x},{y}");
                if cheb <= 3 {
                    assert_eq!(&px[i * 4..i * 4 + 4], &[200, 100, 50, 255]);
                } else {
                    assert_eq!(&px[i * 4..i * 4 + 4], &[0, 0, 0, 0]);
                }
            }
        }
    }

    #[test]
    fn averages_neighbours_and_never_overwrites_covered() {
        // Two covered texels with a one-texel gap between them.
        let (w, h) = (3usize, 1usize);
        let mut px = vec![10u8, 99, 31];
        let cov = vec![true, false, true];
        let out = dilate(&mut px, 1, &cov, w, h, 5).expect("dilate");
        assert_eq!(out, vec![true, true, true]);
        assert_eq!(px, vec![10, 21, 31]); // (10 + 31) / 2 rounded
    }

    #[test]
    fn zero_margin_and_bad_sizes() {
        let mut px = vec![1u8, 2, 3, 4];
        let cov = vec![true, false, false, false];
        assert_eq!(dilate(&mut px, 1, &cov, 2, 2, 0).expect("ok"), cov);
        assert_eq!(px, vec![1, 2, 3, 4]);
        assert!(dilate(&mut px, 4, &cov, 2, 2, 1).is_err());
        assert!(dilate(&mut px, 0, &cov, 2, 2, 1).is_err());
        let mut none: Vec<u8> = Vec::new();
        assert!(dilate(&mut none, 4, &[], 0, 0, 4).expect("empty").is_empty());
    }

    #[test]
    fn empty_coverage_stays_empty() {
        let mut px = vec![7u8; 16];
        let cov = vec![false; 16];
        let out = dilate(&mut px, 1, &cov, 4, 4, 8).expect("dilate");
        assert!(out.iter().all(|&f| !f));
        assert!(px.iter().all(|&p| p == 7));
    }
}
