//! `.usdc` crate writer (USD Core Specification v1.1.0, "## Binary"), targeting crate
//! version 0.8.0 (the minimum the specification allows on write, for the widest reader
//! compatibility).
//!
//! File layout: 88-byte bootstrap, value data, then the `TOKENS`, `STRINGS`, `FIELDS`,
//! `FIELDSETS`, `PATHS` and `SPECS` sections and the table of contents at the very end.
//!
//! Encoding choices:
//! - bool, uchar, int, uint, half, float, token, string, asset, specifier, permission,
//!   variability and value blocks are always inlined; int64/uint64 when they fit 32 bits;
//!   double when a float holds it bit-exactly; vectors when every component is a bit-exact
//!   `i8`; `matrix4d` when it is diagonal with `i8` diagonal entries. Everything else is
//!   stored at an offset. Inlining never changes a bit of the value (`-0.0` and NaN are
//!   stored in full).
//! - arrays are 8-byte aligned (count and data); empty arrays have a zero payload; `int[]`
//!   arrays of 16 or more elements use the compressed integer coding.
//! - identical value data, fields and field sets are written once.
//! - token 0 is the placeholder `;-)` (as in OpenUSD files) and is never used as a path
//!   element, since element token indices carry a sign.
//!
//! Output is deterministic: it depends only on the layer contents and field order.
//! Fields holding [`Value::Unsupported`] carry no data and are omitted.

use super::intcomp;
use super::lz4;
use super::sdf::{Layer, ListOp, SdfPath, SpecType, Specifier, Value, Variability};
use super::usdc_read::{join_path, ty, BOOTSTRAP_SIZE, FLAG_ARRAY, FLAG_COMPRESSED, FLAG_INLINED, MAGIC, PAYLOAD_MASK};
use std::collections::HashMap;

/// Crate version written by [`write_usdc`].
pub const WRITE_VERSION: (u8, u8, u8) = (0, 8, 0);

/// Integer arrays shorter than this are stored uncompressed (as OpenUSD does).
const MIN_COMPRESSED_ARRAY: usize = 16;
const MAX_DEPTH: u32 = 64;

fn spec_type_code(t: SpecType) -> u32 {
    match t {
        SpecType::Attribute => 1,
        SpecType::Prim => 6,
        SpecType::PseudoRoot => 7,
        SpecType::Relationship => 8,
        SpecType::Other(code) => code,
    }
}

fn fnv(tag: u8, bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ u64::from(tag);
    for &b in bytes {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

struct PathNode {
    /// Signed element token index (negative for prim properties).
    elem: i32,
    children: Vec<u32>,
}

#[derive(Default)]
struct Writer {
    /// Crate minor version being written (4..=8); selects the array header layout.
    minor: u8,
    out: Vec<u8>,
    tokens: Vec<String>,
    token_ix: HashMap<String, u32>,
    /// String table: token indices.
    strings: Vec<u32>,
    string_ix: HashMap<u32, u32>,
    paths: Vec<PathNode>,
    path_ix: HashMap<String, u32>,
    fields: Vec<(u32, u64)>,
    field_ix: HashMap<(u32, u64), u32>,
    fieldsets: Vec<u32>,
    fieldset_ix: HashMap<Vec<u32>, u32>,
    /// Hash of written value data -> (offset, length, alignment) candidates.
    blobs: HashMap<u64, Vec<(usize, usize)>>,
}

/// Split an absolute path into `(element, is_prim_property)` pieces such that folding them
/// with [`join_path`] from `/` reproduces the path.
fn split_path(path: &str) -> Result<Vec<(&str, bool)>, String> {
    let bad = || format!("usdc: cannot encode path '{path}'");
    let b = path.as_bytes();
    if b.first() != Some(&b'/') {
        return Err(bad());
    }
    let mut out = Vec::new();
    let mut i = 1usize;
    let name_end = |from: usize, stops: &[u8]| -> usize {
        let mut j = from;
        while j < b.len() && !stops.contains(&b[j]) {
            j += 1;
        }
        j
    };
    let bracket_end = |from: usize, open: u8, close: u8| -> Option<usize> {
        let mut depth = 0usize;
        for (j, &c) in b.iter().enumerate().skip(from) {
            if c == open {
                depth += 1;
            } else if c == close {
                depth -= 1;
                if depth == 0 {
                    return Some(j + 1);
                }
            }
        }
        None
    };
    let mut after_target = false;
    let mut first = true;
    while i < b.len() {
        let c = b[i];
        let (start, end, property) = match c {
            b'{' => (i, bracket_end(i, b'{', b'}').ok_or_else(bad)?, false),
            b'[' => (i, bracket_end(i, b'[', b']').ok_or_else(bad)?, false),
            b'.' => {
                let end = name_end(i + 1, b".[");
                if after_target {
                    // Relational attribute: the element keeps its dot.
                    (i, end, false)
                } else {
                    (i + 1, end, true)
                }
            }
            b'/' if !first => (i + 1, name_end(i + 1, b"/.{["), false),
            b'/' => return Err(bad()),
            _ => {
                // A prim name directly after the leading '/' or a variant selection.
                let ok = first || b[i - 1] == b'}';
                if !ok {
                    return Err(bad());
                }
                (i, name_end(i, b"/.{["), false)
            }
        };
        if end <= start || (c == b'.' && end == i + 1) {
            return Err(bad());
        }
        after_target = c == b'[';
        first = false;
        out.push((&path[start..end], property));
        i = end;
    }
    Ok(out)
}

impl Writer {
    fn token(&mut self, s: &str) -> Result<u32, String> {
        if let Some(&i) = self.token_ix.get(s) {
            return Ok(i);
        }
        if s.contains('\0') {
            return Err("usdc: a token contains a NUL character".into());
        }
        let i = u32::try_from(self.tokens.len()).map_err(|_| "usdc: too many tokens".to_string())?;
        if i > i32::MAX as u32 {
            return Err("usdc: too many tokens".into());
        }
        self.tokens.push(s.to_string());
        self.token_ix.insert(s.to_string(), i);
        Ok(i)
    }

    fn string(&mut self, s: &str) -> Result<u32, String> {
        let t = self.token(s)?;
        if let Some(&i) = self.string_ix.get(&t) {
            return Ok(i);
        }
        let i = u32::try_from(self.strings.len()).map_err(|_| "usdc: too many strings".to_string())?;
        self.strings.push(t);
        self.string_ix.insert(t, i);
        Ok(i)
    }

    /// Index of `path` in the path table, adding it and its ancestors as needed.
    fn path(&mut self, path: &SdfPath) -> Result<u32, String> {
        let s = path.as_str();
        if let Some(&i) = self.path_ix.get(s) {
            return Ok(i);
        }
        let elems = split_path(s)?;
        let mut cur = 0u32;
        let mut text = String::from("/");
        for (elem, property) in elems {
            text = join_path(&text, elem, property);
            cur = match self.path_ix.get(&text) {
                Some(&i) => i,
                None => {
                    let tok = self.token(elem)? as i32;
                    if tok == 0 {
                        return Err(format!("usdc: cannot encode path '{s}'"));
                    }
                    let i = u32::try_from(self.paths.len()).map_err(|_| "usdc: too many paths".to_string())?;
                    self.paths.push(PathNode { elem: if property { -tok } else { tok }, children: Vec::new() });
                    self.paths[cur as usize].children.push(i);
                    self.path_ix.insert(text.clone(), i);
                    i
                }
            };
        }
        if text != s {
            return Err(format!("usdc: cannot encode path '{s}'"));
        }
        Ok(cur)
    }

    fn align8(&mut self) {
        let pad = (8 - self.out.len() % 8) % 8;
        self.out.resize(self.out.len() + pad, 0);
    }

    /// Write `bytes` (optionally 8-byte aligned) unless identical data of the same kind was
    /// already written; returns the offset.
    fn blob(&mut self, tag: u8, bytes: &[u8], align: bool) -> Result<u64, String> {
        let h = fnv(tag, bytes);
        if let Some(c) = self.blobs.get(&h) {
            for &(off, len) in c {
                if len == bytes.len() && &self.out[off..off + len] == bytes {
                    return Ok(off as u64);
                }
            }
        }
        if align {
            self.align8();
        }
        let off = self.out.len();
        if off as u64 > PAYLOAD_MASK {
            return Err("usdc: file too large".into());
        }
        self.out.extend_from_slice(bytes);
        self.blobs.entry(h).or_default().push((off, bytes.len()));
        Ok(off as u64)
    }

    fn inlined(t: u8, payload: u32) -> u64 {
        FLAG_INLINED | (u64::from(t) << 48) | u64::from(payload)
    }

    fn scalar(&mut self, t: u8, bytes: &[u8]) -> Result<u64, String> {
        Ok((u64::from(t) << 48) | self.blob(t, bytes, false)?)
    }

    /// Array value: `n` elements whose serialized form is `body`.
    fn array(&mut self, t: u8, n: usize, body: &[u8], compressed: bool) -> Result<u64, String> {
        let head = FLAG_ARRAY | (u64::from(t) << 48);
        if n == 0 {
            return Ok(head);
        }
        let mut data = Vec::with_capacity(body.len() + 8);
        if self.minor >= 7 {
            data.extend_from_slice(&(n as u64).to_le_bytes());
        } else {
            let n32 = u32::try_from(n).map_err(|_| "usdc: array too large for this crate version".to_string())?;
            if self.minor < 5 {
                // Legacy rank word.
                data.extend_from_slice(&1u32.to_le_bytes());
            }
            data.extend_from_slice(&n32.to_le_bytes());
        }
        data.extend_from_slice(body);
        let tag = t | if compressed { 0xC0 } else { 0x80 };
        let off = self.blob(tag, &data, true)?;
        Ok(head | if compressed { FLAG_COMPRESSED } else { 0 } | off)
    }

    fn index_array(&mut self, t: u8, idx: &[u32]) -> Result<u64, String> {
        let body: Vec<u8> = idx.iter().flat_map(|i| i.to_le_bytes()).collect();
        self.array(t, idx.len(), &body, false)
    }

    fn token_indices(&mut self, items: &[String]) -> Result<Vec<u32>, String> {
        items.iter().map(|s| self.token(s)).collect()
    }

    fn string_indices(&mut self, items: &[String]) -> Result<Vec<u32>, String> {
        items.iter().map(|s| self.string(s)).collect()
    }

    fn path_indices(&mut self, items: &[SdfPath]) -> Result<Vec<u32>, String> {
        items.iter().map(|p| self.path(p)).collect()
    }

    fn vector(&mut self, t: u8, idx: &[u32]) -> Result<u64, String> {
        let mut data = Vec::with_capacity(8 + idx.len() * 4);
        data.extend_from_slice(&(idx.len() as u64).to_le_bytes());
        for i in idx {
            data.extend_from_slice(&i.to_le_bytes());
        }
        self.scalar(t, &data)
    }

    fn list_op(&mut self, t: u8, op: &ListOp<u32>) -> Result<u64, String> {
        let mut header = 0u8;
        let mut data = vec![0u8];
        let mut put = |bit: u8, items: &[u32], header: &mut u8| {
            if !items.is_empty() {
                *header |= bit;
                data.extend_from_slice(&(items.len() as u64).to_le_bytes());
                for i in items {
                    data.extend_from_slice(&i.to_le_bytes());
                }
            }
        };
        if let Some(e) = &op.explicit {
            header |= 0x01;
            put(0x02, e, &mut header);
        }
        put(0x04, &op.added, &mut header);
        put(0x20, &op.prepended, &mut header);
        put(0x40, &op.appended, &mut header);
        put(0x08, &op.deleted, &mut header);
        put(0x10, &op.ordered, &mut header);
        data[0] = header;
        self.scalar(t, &data)
    }

    fn map_list_op<T>(
        &mut self,
        op: &ListOp<T>,
        mut f: impl FnMut(&mut Self, &[T]) -> Result<Vec<u32>, String>,
    ) -> Result<ListOp<u32>, String> {
        Ok(ListOp {
            explicit: match &op.explicit {
                Some(e) => Some(f(self, e)?),
                None => None,
            },
            added: f(self, &op.added)?,
            prepended: f(self, &op.prepended)?,
            appended: f(self, &op.appended)?,
            deleted: f(self, &op.deleted)?,
            ordered: f(self, &op.ordered)?,
        })
    }

    fn vec_f32(&mut self, t: u8, v: &[f32]) -> Result<u64, String> {
        let mut payload = [0u8; 4];
        let exact = v.iter().enumerate().all(|(i, &c)| {
            let q = c as i8;
            payload[i] = q as u8;
            f32::from(q).to_bits() == c.to_bits()
        });
        if exact {
            return Ok(Self::inlined(t, u32::from_le_bytes(payload)));
        }
        let bytes: Vec<u8> = v.iter().flat_map(|c| c.to_le_bytes()).collect();
        self.scalar(t, &bytes)
    }

    fn vec_f64(&mut self, t: u8, v: &[f64]) -> Result<u64, String> {
        let mut payload = [0u8; 4];
        let exact = v.iter().enumerate().all(|(i, &c)| {
            let q = c as i8;
            payload[i] = q as u8;
            f64::from(q).to_bits() == c.to_bits()
        });
        if exact {
            return Ok(Self::inlined(t, u32::from_le_bytes(payload)));
        }
        let bytes: Vec<u8> = v.iter().flat_map(|c| c.to_le_bytes()).collect();
        self.scalar(t, &bytes)
    }

    fn vec_i32(&mut self, t: u8, v: &[i32]) -> Result<u64, String> {
        let mut payload = [0u8; 4];
        let exact = v.iter().enumerate().all(|(i, &c)| match i8::try_from(c) {
            Ok(q) => {
                payload[i] = q as u8;
                true
            }
            Err(_) => false,
        });
        if exact {
            return Ok(Self::inlined(t, u32::from_le_bytes(payload)));
        }
        let bytes: Vec<u8> = v.iter().flat_map(|c| c.to_le_bytes()).collect();
        self.scalar(t, &bytes)
    }

    fn matrix4d(&mut self, m: &[f64; 16]) -> Result<u64, String> {
        let mut payload = [0u8; 4];
        let diagonal = m.iter().enumerate().all(|(i, &c)| {
            if i % 5 == 0 {
                let q = c as i8;
                payload[i / 5] = q as u8;
                f64::from(q).to_bits() == c.to_bits()
            } else {
                c.to_bits() == 0
            }
        });
        if diagonal {
            return Ok(Self::inlined(ty::MATRIX4D, u32::from_le_bytes(payload)));
        }
        let bytes: Vec<u8> = m.iter().flat_map(|c| c.to_le_bytes()).collect();
        self.scalar(ty::MATRIX4D, &bytes)
    }

    fn pod_array<T, const N: usize>(&mut self, t: u8, items: &[T], to_bytes: impl Fn(&T) -> [u8; N]) -> Result<u64, String> {
        let mut body = Vec::with_capacity(items.len() * N);
        for it in items {
            body.extend_from_slice(&to_bytes(it));
        }
        self.array(t, items.len(), &body, false)
    }

    fn dictionary(&mut self, items: &[(String, Value)], depth: u32) -> Result<u64, String> {
        let kept: Vec<&(String, Value)> = items.iter().filter(|(_, v)| !matches!(v, Value::Unsupported(_))).collect();
        let start = self.out.len();
        self.out.extend_from_slice(&(kept.len() as u64).to_le_bytes());
        for (key, value) in kept {
            let k = self.string(key)?;
            self.out.extend_from_slice(&k.to_le_bytes());
            // Relative offset to the value representation, which follows the value's data.
            let loc = self.out.len();
            self.out.extend_from_slice(&0i64.to_le_bytes());
            let rep = self.pack(value, depth + 1)?;
            let rel = (self.out.len() - loc) as i64;
            self.out[loc..loc + 8].copy_from_slice(&rel.to_le_bytes());
            self.out.extend_from_slice(&rep.to_le_bytes());
        }
        if start as u64 > PAYLOAD_MASK {
            return Err("usdc: file too large".into());
        }
        Ok((u64::from(ty::DICTIONARY) << 48) | start as u64)
    }

    /// Encode a value, writing its data if needed; returns the value representation.
    fn pack(&mut self, value: &Value, depth: u32) -> Result<u64, String> {
        if depth > MAX_DEPTH {
            return Err("usdc: values nested too deeply".into());
        }
        Ok(match value {
            Value::Bool(b) => Self::inlined(ty::BOOL, u32::from(*b)),
            Value::UChar(x) => Self::inlined(ty::UCHAR, u32::from(*x)),
            Value::Int(x) => Self::inlined(ty::INT, *x as u32),
            Value::UInt(x) => Self::inlined(ty::UINT, *x),
            Value::Int64(x) => match i32::try_from(*x) {
                Ok(s) => Self::inlined(ty::INT64, s as u32),
                Err(_) => self.scalar(ty::INT64, &x.to_le_bytes())?,
            },
            Value::UInt64(x) => match u32::try_from(*x) {
                Ok(s) => Self::inlined(ty::UINT64, s),
                Err(_) => self.scalar(ty::UINT64, &x.to_le_bytes())?,
            },
            Value::Half(h) => Self::inlined(ty::HALF, u32::from(*h)),
            Value::Float(x) => Self::inlined(ty::FLOAT, x.to_bits()),
            Value::Double(x) => {
                let f = *x as f32;
                if !x.is_nan() && f64::from(f).to_bits() == x.to_bits() {
                    Self::inlined(ty::DOUBLE, f.to_bits())
                } else {
                    self.scalar(ty::DOUBLE, &x.to_le_bytes())?
                }
            }
            Value::String(s) => Self::inlined(ty::STRING, self.string(s)?),
            Value::Token(s) => Self::inlined(ty::TOKEN, self.token(s)?),
            Value::Asset(s) => Self::inlined(ty::ASSET, self.token(s)?),
            Value::Vec2f(v) => self.vec_f32(ty::VEC2F, v)?,
            Value::Vec3f(v) => self.vec_f32(ty::VEC3F, v)?,
            Value::Vec4f(v) => self.vec_f32(ty::VEC4F, v)?,
            Value::Vec2d(v) => self.vec_f64(ty::VEC2D, v)?,
            Value::Vec3d(v) => self.vec_f64(ty::VEC3D, v)?,
            Value::Vec4d(v) => self.vec_f64(ty::VEC4D, v)?,
            Value::Vec2i(v) => self.vec_i32(ty::VEC2I, v)?,
            Value::Vec3i(v) => self.vec_i32(ty::VEC3I, v)?,
            Value::Vec4i(v) => self.vec_i32(ty::VEC4I, v)?,
            Value::Quatf(q) => {
                let bytes: Vec<u8> = q.iter().flat_map(|c| c.to_le_bytes()).collect();
                self.scalar(ty::QUATF, &bytes)?
            }
            Value::Quatd(q) => {
                let bytes: Vec<u8> = q.iter().flat_map(|c| c.to_le_bytes()).collect();
                self.scalar(ty::QUATD, &bytes)?
            }
            Value::Matrix4d(m) => self.matrix4d(m)?,
            Value::BoolArray(a) => self.pod_array(ty::BOOL, a, |b| [u8::from(*b)])?,
            Value::IntArray(a) => {
                if a.len() >= MIN_COMPRESSED_ARRAY && self.minor >= 5 {
                    let comp = intcomp::compress_i32(a)?;
                    let mut body = Vec::with_capacity(comp.len() + 8);
                    body.extend_from_slice(&(comp.len() as u64).to_le_bytes());
                    body.extend_from_slice(&comp);
                    self.array(ty::INT, a.len(), &body, true)?
                } else {
                    self.pod_array(ty::INT, a, |x| x.to_le_bytes())?
                }
            }
            Value::FloatArray(a) => self.pod_array(ty::FLOAT, a, |x| x.to_le_bytes())?,
            Value::DoubleArray(a) => self.pod_array(ty::DOUBLE, a, |x| x.to_le_bytes())?,
            Value::TokenArray(a) => {
                let idx = self.token_indices(a)?;
                self.index_array(ty::TOKEN, &idx)?
            }
            Value::StringArray(a) => {
                let idx = self.string_indices(a)?;
                self.index_array(ty::STRING, &idx)?
            }
            Value::AssetArray(a) => {
                let idx = self.string_indices(a)?;
                self.index_array(ty::ASSET, &idx)?
            }
            Value::Vec2fArray(a) => self.pod_array(ty::VEC2F, a, f32_bytes::<2, 8>)?,
            Value::Vec3fArray(a) => self.pod_array(ty::VEC3F, a, f32_bytes::<3, 12>)?,
            Value::Vec4fArray(a) => self.pod_array(ty::VEC4F, a, f32_bytes::<4, 16>)?,
            Value::Vec2dArray(a) => self.pod_array(ty::VEC2D, a, f64_bytes::<2, 16>)?,
            Value::Vec3dArray(a) => self.pod_array(ty::VEC3D, a, f64_bytes::<3, 24>)?,
            Value::Matrix4dArray(a) => self.pod_array(ty::MATRIX4D, a, f64_bytes::<16, 128>)?,
            Value::TokenVector(a) => {
                let idx = self.token_indices(a)?;
                self.vector(ty::TOKEN_VECTOR, &idx)?
            }
            Value::PathVector(a) => {
                let idx = self.path_indices(a)?;
                self.vector(ty::PATH_VECTOR, &idx)?
            }
            Value::TokenListOp(op) => {
                let op = self.map_list_op(op, |w, items| w.token_indices(items))?;
                self.list_op(ty::TOKEN_LIST_OP, &op)?
            }
            Value::StringListOp(op) => {
                let op = self.map_list_op(op, |w, items| w.string_indices(items))?;
                self.list_op(ty::STRING_LIST_OP, &op)?
            }
            Value::PathListOp(op) => {
                let op = self.map_list_op(op, |w, items| w.path_indices(items))?;
                self.list_op(ty::PATH_LIST_OP, &op)?
            }
            Value::Dictionary(items) => self.dictionary(items, depth)?,
            Value::Specifier(s) => Self::inlined(
                ty::SPECIFIER,
                match s {
                    Specifier::Def => 0,
                    Specifier::Over => 1,
                    Specifier::Class => 2,
                },
            ),
            Value::Variability(v) => Self::inlined(
                ty::VARIABILITY,
                match v {
                    Variability::Varying => 0,
                    Variability::Uniform => 1,
                },
            ),
            Value::Permission(p) => Self::inlined(ty::PERMISSION, u32::from(*p)),
            Value::ValueBlock => Self::inlined(ty::VALUE_BLOCK, 0),
            Value::Unsupported(name) => return Err(format!("usdc: cannot write unsupported value of type '{name}'")),
        })
    }

    /// Pre-order path arrays: `(path indices, element token indices, jumps)`.
    fn path_arrays(&self) -> (Vec<u32>, Vec<i32>, Vec<i32>) {
        let n = self.paths.len();
        // Pre-order with an explicit stack; `last` marks the last child of its parent.
        let mut order: Vec<(u32, bool)> = Vec::with_capacity(n);
        let mut stack: Vec<(u32, bool)> = vec![(0, true)];
        while let Some((node, last)) = stack.pop() {
            order.push((node, last));
            let ch = &self.paths[node as usize].children;
            for (k, &c) in ch.iter().enumerate().rev() {
                stack.push((c, k + 1 == ch.len()));
            }
        }
        // Subtree sizes, children before parents.
        let mut size = vec![1i64; n];
        for &(node, _) in order.iter().rev() {
            let total: i64 = self.paths[node as usize].children.iter().map(|&c| size[c as usize]).sum();
            size[node as usize] += total;
        }
        let mut idx = Vec::with_capacity(n);
        let mut elems = Vec::with_capacity(n);
        let mut jumps = Vec::with_capacity(n);
        for &(node, last) in &order {
            let p = &self.paths[node as usize];
            idx.push(node);
            elems.push(p.elem);
            let has_child = !p.children.is_empty();
            jumps.push(match (has_child, !last) {
                (true, true) => size[node as usize] as i32,
                (false, true) => 0,
                (true, false) => -1,
                (false, false) => -2,
            });
        }
        (idx, elems, jumps)
    }

    fn put_u64(&mut self, v: u64) {
        self.out.extend_from_slice(&v.to_le_bytes());
    }

    fn put_sized(&mut self, data: &[u8]) {
        self.put_u64(data.len() as u64);
        self.out.extend_from_slice(data);
    }
}

fn f32_bytes<const D: usize, const N: usize>(v: &[f32; D]) -> [u8; N] {
    let mut out = [0u8; N];
    for (i, c) in v.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&c.to_le_bytes());
    }
    out
}

fn f64_bytes<const D: usize, const N: usize>(v: &[f64; D]) -> [u8; N] {
    let mut out = [0u8; N];
    for (i, c) in v.iter().enumerate() {
        out[i * 8..i * 8 + 8].copy_from_slice(&c.to_le_bytes());
    }
    out
}

/// Serialize a layer as a crate file (version 0.8.0).
pub fn write_usdc(layer: &Layer) -> Result<Vec<u8>, String> {
    write_usdc_with_version(layer, WRITE_VERSION)
}

/// Serialize a layer as a crate file of version `0.4.0` to `0.8.0`. The versions differ in
/// the array header (rank word before 0.5.0, 32-bit counts before 0.7.0) and in integer array
/// compression (from 0.5.0). Versions below 0.8.0 are outside what the specification allows
/// writers to produce; they exist for old readers and for testing the legacy read paths.
pub fn write_usdc_with_version(layer: &Layer, version: (u8, u8, u8)) -> Result<Vec<u8>, String> {
    if version.0 != 0 || !(4..=8).contains(&version.1) || version.2 != 0 {
        return Err(format!("usdc: cannot write crate version {}.{}.{}", version.0, version.1, version.2));
    }
    let mut w = Writer { minor: version.1, ..Writer::default() };
    w.out.extend_from_slice(MAGIC);
    w.out.extend_from_slice(&[version.0, version.1, version.2, 0, 0, 0, 0, 0]);
    w.out.resize(BOOTSTRAP_SIZE, 0);

    // Token 0 is a placeholder; path 0 is the root, whose element is the empty token.
    w.token(";-)")?;
    let root_elem = w.token("")? as i32;
    w.paths.push(PathNode { elem: root_elem, children: Vec::new() });
    w.path_ix.insert("/".into(), 0);

    // Register every spec path first so the path table follows the layer order.
    for path in layer.specs.keys() {
        w.path(path)?;
    }
    let mut spec_paths: Vec<u32> = Vec::with_capacity(layer.specs.len());
    let mut spec_sets: Vec<u32> = Vec::with_capacity(layer.specs.len());
    let mut spec_forms: Vec<u32> = Vec::with_capacity(layer.specs.len());
    for (path, spec) in &layer.specs {
        let mut set: Vec<u32> = Vec::with_capacity(spec.fields.len() + 1);
        for (name, value) in &spec.fields {
            if matches!(value, Value::Unsupported(_)) {
                continue;
            }
            let key = (w.token(name)?, w.pack(value, 0)?);
            let next = u32::try_from(w.fields.len()).map_err(|_| "usdc: too many fields".to_string())?;
            let fi = *w.field_ix.entry(key).or_insert(next);
            if fi == next {
                w.fields.push(key);
            }
            set.push(fi);
        }
        set.push(u32::MAX);
        let si = match w.fieldset_ix.get(&set) {
            Some(&i) => i,
            None => {
                let i = u32::try_from(w.fieldsets.len()).map_err(|_| "usdc: too many field sets".to_string())?;
                w.fieldsets.extend_from_slice(&set);
                w.fieldset_ix.insert(set, i);
                i
            }
        };
        spec_paths.push(w.path(path)?);
        spec_sets.push(si);
        spec_forms.push(spec_type_code(spec.spec_type));
    }

    let mut toc: Vec<(&str, usize, usize)> = Vec::new();

    // TOKENS
    let start = w.out.len();
    let mut blob: Vec<u8> = Vec::new();
    for t in &w.tokens {
        blob.extend_from_slice(t.as_bytes());
        blob.push(0);
    }
    let comp = lz4::compress(&blob)?;
    w.put_u64(w.tokens.len() as u64);
    w.put_u64(blob.len() as u64);
    w.put_sized(&comp);
    toc.push(("TOKENS", start, w.out.len() - start));

    // STRINGS
    let start = w.out.len();
    w.put_u64(w.strings.len() as u64);
    let raw: Vec<u8> = w.strings.iter().flat_map(|i| i.to_le_bytes()).collect();
    w.out.extend_from_slice(&raw);
    toc.push(("STRINGS", start, w.out.len() - start));

    // FIELDS
    let start = w.out.len();
    let names: Vec<u32> = w.fields.iter().map(|f| f.0).collect();
    let reps: Vec<u8> = w.fields.iter().flat_map(|f| f.1.to_le_bytes()).collect();
    w.put_u64(w.fields.len() as u64);
    w.put_sized(&intcomp::compress_u32(&names)?);
    let comp = if reps.is_empty() { Vec::new() } else { lz4::compress(&reps)? };
    w.put_sized(&comp);
    toc.push(("FIELDS", start, w.out.len() - start));

    // FIELDSETS
    let start = w.out.len();
    w.put_u64(w.fieldsets.len() as u64);
    let comp = intcomp::compress_u32(&w.fieldsets)?;
    w.put_sized(&comp);
    toc.push(("FIELDSETS", start, w.out.len() - start));

    // PATHS
    let start = w.out.len();
    let (idx, elems, jumps) = w.path_arrays();
    w.put_u64(w.paths.len() as u64);
    w.put_u64(idx.len() as u64);
    w.put_sized(&intcomp::compress_u32(&idx)?);
    w.put_sized(&intcomp::compress_i32(&elems)?);
    w.put_sized(&intcomp::compress_i32(&jumps)?);
    toc.push(("PATHS", start, w.out.len() - start));

    // SPECS
    let start = w.out.len();
    w.put_u64(spec_paths.len() as u64);
    w.put_sized(&intcomp::compress_u32(&spec_paths)?);
    w.put_sized(&intcomp::compress_u32(&spec_sets)?);
    w.put_sized(&intcomp::compress_u32(&spec_forms)?);
    toc.push(("SPECS", start, w.out.len() - start));

    // Table of contents, at the end of the file.
    let toc_offset = w.out.len() as u64;
    w.put_u64(toc.len() as u64);
    for (name, start, size) in toc {
        let mut n = [0u8; 16];
        n[..name.len()].copy_from_slice(name.as_bytes());
        w.out.extend_from_slice(&n);
        w.put_u64(start as u64);
        w.put_u64(size as u64);
    }
    w.out[16..24].copy_from_slice(&toc_offset.to_le_bytes());
    Ok(w.out)
}
