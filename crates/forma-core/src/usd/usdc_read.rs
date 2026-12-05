//! `.usdc` crate reader (USD Core Specification v1.1.0, "## Binary").
//!
//! [`read_usdc`] parses the bootstrap, the table of contents and the `TOKENS`, `STRINGS`,
//! `FIELDS`, `FIELDSETS`, `PATHS` and `SPECS` sections, rebuilds the path tree and decodes
//! every field value into [`Value`]. Crate versions 0.4.0 through 0.13.x are accepted
//! (0.13 only changes spline data, which is skipped). Older files (uncompressed structural
//! sections) are refused.
//!
//! Value types without a [`Value`] variant (half/int64/uint arrays, half vectors, matrix2d/3d,
//! quaternion and integer-vector arrays, references, payloads, variant selections, time
//! samples, time codes, path expressions, relocates, splines, the non-token vectors, ...)
//! become [`Value::Unsupported`] carrying the type name; their data is never touched.
//!
//! Safety: every read is bounds-checked, no element count is trusted before it is checked
//! against the bytes that back it, and all decoded data is charged to a budget derived from
//! the input size, so a small file cannot make the reader allocate without bound. Malformed
//! input yields `Err`, never a panic.
//!
//! Layout notes where the specification text is ambiguous (verified against the AOUSD sample
//! files): the bootstrap is 88 bytes (TOC offset at byte 16); the `PATHS` section holds the
//! path count twice (table size, then encoded entry count); dictionary keys and string
//! values are indices into `STRINGS`; LZ4 chunk sizes are `i32`.

use super::intcomp;
use super::lz4;
use super::sdf::{Layer, ListOp, SdfPath, Spec, SpecType, Specifier, Value, Variability};
use std::collections::{BTreeMap, HashSet};

pub(crate) const MAGIC: &[u8; 8] = b"PXR-USDC";
/// Size of the bootstrap: magic, version, TOC offset, 64 reserved bytes.
pub(crate) const BOOTSTRAP_SIZE: usize = 88;

pub(crate) const FLAG_ARRAY: u64 = 1 << 63;
pub(crate) const FLAG_INLINED: u64 = 1 << 62;
pub(crate) const FLAG_COMPRESSED: u64 = 1 << 61;
pub(crate) const PAYLOAD_MASK: u64 = (1 << 48) - 1;

/// Crate value type ids (core spec "Type Table").
pub(crate) mod ty {
    pub const BOOL: u8 = 1;
    pub const UCHAR: u8 = 2;
    pub const INT: u8 = 3;
    pub const UINT: u8 = 4;
    pub const INT64: u8 = 5;
    pub const UINT64: u8 = 6;
    pub const HALF: u8 = 7;
    pub const FLOAT: u8 = 8;
    pub const DOUBLE: u8 = 9;
    pub const STRING: u8 = 10;
    pub const TOKEN: u8 = 11;
    pub const ASSET: u8 = 12;
    pub const MATRIX4D: u8 = 15;
    pub const QUATD: u8 = 16;
    pub const QUATF: u8 = 17;
    pub const VEC2D: u8 = 19;
    pub const VEC2F: u8 = 20;
    pub const VEC2I: u8 = 22;
    pub const VEC3D: u8 = 23;
    pub const VEC3F: u8 = 24;
    pub const VEC3I: u8 = 26;
    pub const VEC4D: u8 = 27;
    pub const VEC4F: u8 = 28;
    pub const VEC4I: u8 = 30;
    pub const DICTIONARY: u8 = 31;
    pub const TOKEN_LIST_OP: u8 = 32;
    pub const STRING_LIST_OP: u8 = 33;
    pub const PATH_LIST_OP: u8 = 34;
    pub const PATH_VECTOR: u8 = 40;
    pub const TOKEN_VECTOR: u8 = 41;
    pub const SPECIFIER: u8 = 42;
    pub const PERMISSION: u8 = 43;
    pub const VARIABILITY: u8 = 44;
    pub const VALUE_BLOCK: u8 = 51;
    pub const VALUE: u8 = 52;
}

/// Type-table names, indexed by type id.
const TYPE_NAMES: [&str; 60] = [
    "Unknown",
    "bool",
    "uchar",
    "int",
    "uint",
    "int64",
    "uint64",
    "half",
    "float",
    "double",
    "string",
    "token",
    "asset",
    "matrix2d",
    "matrix3d",
    "matrix4d",
    "quatd",
    "quatf",
    "quath",
    "double2",
    "float2",
    "half2",
    "int2",
    "double3",
    "float3",
    "half3",
    "int3",
    "double4",
    "float4",
    "half4",
    "int4",
    "dictionary",
    "TokenListOp",
    "StringListOp",
    "PathListOp",
    "ReferenceListOp",
    "IntListOp",
    "Int64ListOp",
    "UIntListOp",
    "UInt64ListOp",
    "PathVector",
    "TokenVector",
    "Specifier",
    "Permission",
    "Variability",
    "VariantSelectionMap",
    "TimeSamples",
    "Payload",
    "DoubleVector",
    "LayerOffsetVector",
    "StringVector",
    "ValueBlock",
    "Value",
    "UnregisteredValue",
    "UnregisteredValueListOp",
    "PayloadListOp",
    "TimeCode",
    "PathExpression",
    "Relocates",
    "Spline",
];

/// Crate spec form codes.
pub(crate) fn spec_type_from_code(code: u32) -> SpecType {
    match code {
        1 => SpecType::Attribute,
        6 => SpecType::Prim,
        7 => SpecType::PseudoRoot,
        8 => SpecType::Relationship,
        other => SpecType::Other(other),
    }
}

/// Maximum nesting of dictionaries / indirect values.
const MAX_DEPTH: u32 = 32;

/// One table-of-contents entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrateSection {
    pub name: String,
    pub start: u64,
    pub size: u64,
}

/// Bootstrap and table of contents of a crate file (structure only, no section parsing).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrateInfo {
    /// `(major, minor, patch)`.
    pub version: (u8, u8, u8),
    pub toc_offset: u64,
    pub sections: Vec<CrateSection>,
}

/// Bounds-checked little-endian cursor over the whole file.
#[derive(Clone, Copy)]
struct Cur<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Cur<'a> {
    fn at(b: &'a [u8], pos: u64) -> Result<Self, String> {
        let pos = usize::try_from(pos).map_err(|_| "usdc: offset out of range".to_string())?;
        if pos > b.len() {
            return Err("usdc: offset past end of file".into());
        }
        Ok(Self { b, pos })
    }

    fn remaining(&self) -> usize {
        self.b.len() - self.pos
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or("usdc: size overflow")?;
        let s = self.b.get(self.pos..end).ok_or("usdc: read past end of file")?;
        self.pos = end;
        Ok(s)
    }

    fn arr<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let s = self.take(N)?;
        let mut a = [0u8; N];
        a.copy_from_slice(s);
        Ok(a)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.arr::<1>()?[0])
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.arr()?))
    }

    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.arr()?))
    }

    fn i64(&mut self) -> Result<i64, String> {
        Ok(i64::from_le_bytes(self.arr()?))
    }

    /// A `u64` count that must fit `usize`.
    fn count(&mut self) -> Result<usize, String> {
        usize::try_from(self.u64()?).map_err(|_| "usdc: count out of range".to_string())
    }

    /// A `u64` byte size followed by that many bytes.
    fn sized(&mut self) -> Result<&'a [u8], String> {
        let n = self.count()?;
        self.take(n)
    }
}

/// Parse the bootstrap and table of contents, checking that every section lies inside the
/// file. Does not decode any section.
pub fn crate_info(bytes: &[u8]) -> Result<CrateInfo, String> {
    if bytes.len() < 24 || &bytes[..8] != MAGIC {
        return Err("usdc: not a crate file (missing PXR-USDC header)".into());
    }
    let version = (bytes[8], bytes[9], bytes[10]);
    let mut cur = Cur { b: bytes, pos: 16 };
    let toc_offset = cur.u64()?;
    let mut toc = Cur::at(bytes, toc_offset)?;
    let n = toc.count()?;
    if n > toc.remaining() / 32 {
        return Err("usdc: table of contents past end of file".into());
    }
    let mut sections = Vec::with_capacity(n);
    for _ in 0..n {
        let raw = toc.take(16)?;
        let len = raw.iter().position(|&c| c == 0).unwrap_or(16);
        let name = String::from_utf8_lossy(&raw[..len]).into_owned();
        let start = toc.u64()?;
        let size = toc.u64()?;
        let end = start.checked_add(size).ok_or("usdc: section size overflow")?;
        if end > bytes.len() as u64 {
            return Err(format!("usdc: section {name} past end of file"));
        }
        sections.push(CrateSection { name, start, size });
    }
    Ok(CrateInfo { version, toc_offset, sections })
}

struct Reader<'a> {
    b: &'a [u8],
    version: (u8, u8, u8),
    /// Remaining decode budget in bytes.
    budget: usize,
    tokens: Vec<String>,
    strings: Vec<u32>,
    fields: Vec<(u32, u64)>,
    fieldsets: Vec<u32>,
    paths: Vec<Option<SdfPath>>,
}

/// A path index that resolves to nothing usable (the empty path, or an unrepresentable one).
struct NoPath;

impl<'a> Reader<'a> {
    fn charge(&mut self, n: usize) -> Result<(), String> {
        if n > self.budget {
            return Err("usdc: decoded data exceeds the size budget for this file".into());
        }
        self.budget -= n;
        Ok(())
    }

    /// Charge `count * size` bytes.
    fn charge_n(&mut self, count: usize, size: usize) -> Result<(), String> {
        self.charge(count.checked_mul(size).ok_or("usdc: size overflow")?)
    }

    fn lz4(&mut self, src: &[u8], max_out: usize) -> Result<Vec<u8>, String> {
        let out = lz4::decompress(src, max_out.min(self.budget))?;
        self.charge(out.len())?;
        Ok(out)
    }

    /// A compressed integer array: `u64` compressed size, then the data.
    fn ints32(&mut self, cur: &mut Cur<'a>, n: usize) -> Result<Vec<i32>, String> {
        let data = cur.sized()?;
        self.charge_n(n, 4)?;
        let bound = intcomp::encoded_bound(n, 4).ok_or("usdc: integer array too large")?;
        if n == 0 {
            return Ok(Vec::new());
        }
        let encoded = self.lz4(data, bound)?;
        if encoded.len() < 4 + (n * 2).div_ceil(8) {
            return Err("usdc: compressed integers too short for the element count".into());
        }
        intcomp::decode_i32(&encoded, n)
    }

    fn section(&self, info: &CrateInfo, name: &str) -> Result<Option<Cur<'a>>, String> {
        match info.sections.iter().find(|s| s.name == name) {
            Some(s) if s.size > 0 => Ok(Some(Cur::at(self.b, s.start)?)),
            _ => Ok(None),
        }
    }

    fn read_tokens(&mut self, mut cur: Cur<'a>) -> Result<(), String> {
        let n = cur.count()?;
        let uncompressed = cur.count()?;
        let data = cur.sized()?;
        if n > uncompressed {
            return Err("usdc: token count exceeds the token data size".into());
        }
        let raw = self.lz4(data, uncompressed)?;
        if raw.len() != uncompressed {
            return Err("usdc: token data size mismatch".into());
        }
        if n > 0 && raw.last() != Some(&0) {
            return Err("usdc: token data is not null terminated".into());
        }
        self.charge_n(n, std::mem::size_of::<String>())?;
        let mut tokens = Vec::with_capacity(n);
        if n > 0 {
            for part in raw[..raw.len() - 1].split(|&c| c == 0) {
                tokens.push(String::from_utf8_lossy(part).into_owned());
            }
        }
        if tokens.len() != n {
            return Err(format!("usdc: expected {n} tokens, found {}", tokens.len()));
        }
        self.tokens = tokens;
        Ok(())
    }

    fn read_strings(&mut self, mut cur: Cur<'a>) -> Result<(), String> {
        let n = cur.count()?;
        if n > cur.remaining() / 4 {
            return Err("usdc: string table past end of file".into());
        }
        let raw = cur.take(n * 4)?;
        self.charge(raw.len())?;
        self.strings = raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        Ok(())
    }

    fn read_fields(&mut self, mut cur: Cur<'a>) -> Result<(), String> {
        let n = cur.count()?;
        let names = self.ints32(&mut cur, n)?;
        let data = cur.sized()?;
        let size = n.checked_mul(8).ok_or("usdc: field count overflow")?;
        let reps = if n == 0 { Vec::new() } else { self.lz4(data, size)? };
        if reps.len() != size {
            return Err("usdc: field value representations size mismatch".into());
        }
        self.fields = names
            .iter()
            .zip(reps.chunks_exact(8))
            .map(|(&name, c)| (name as u32, u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])))
            .collect();
        Ok(())
    }

    fn read_fieldsets(&mut self, mut cur: Cur<'a>) -> Result<(), String> {
        let n = cur.count()?;
        self.fieldsets = self.ints32(&mut cur, n)?.into_iter().map(|v| v as u32).collect();
        Ok(())
    }

    fn read_paths(&mut self, mut cur: Cur<'a>) -> Result<(), String> {
        let n_paths = cur.count()?;
        let n = cur.count()?;
        self.charge_n(n_paths, std::mem::size_of::<Option<SdfPath>>())?;
        let path_idx = self.ints32(&mut cur, n)?;
        let elems = self.ints32(&mut cur, n)?;
        let jumps = self.ints32(&mut cur, n)?;
        let mut paths: Vec<Option<String>> = vec![None; n_paths];
        if n == 0 {
            self.paths = Vec::new();
            self.paths.resize(n_paths, None);
            return Ok(());
        }
        const NONE: usize = usize::MAX;
        let mut visited = vec![false; n];
        // (entry index, parent path index)
        let mut stack: Vec<(usize, usize)> = vec![(0, NONE)];
        while let Some((mut i, mut parent)) = stack.pop() {
            loop {
                if i >= n {
                    return Err("usdc: path tree runs past its arrays".into());
                }
                if std::mem::replace(&mut visited[i], true) {
                    return Err("usdc: path tree visits an entry twice".into());
                }
                let pi = path_idx[i] as u32 as usize;
                if pi >= n_paths {
                    return Err("usdc: path index out of range".into());
                }
                if paths[pi].is_some() {
                    return Err("usdc: duplicate path index".into());
                }
                let path = if parent == NONE {
                    "/".to_string()
                } else {
                    let e = elems[i];
                    let tok = self
                        .tokens
                        .get(e.unsigned_abs() as usize)
                        .ok_or("usdc: path element token index out of range")?;
                    let base = paths[parent].as_deref().unwrap_or("/");
                    self.budget = self
                        .budget
                        .checked_sub(base.len() + tok.len() + 1)
                        .ok_or("usdc: decoded data exceeds the size budget for this file")?;
                    join_path(base, tok, e < 0)
                };
                paths[pi] = Some(path);
                let j = jumps[i];
                let has_child = j > 0 || j == -1;
                let has_sibling = j >= 0;
                if has_child {
                    if has_sibling {
                        let sib = i.checked_add(j as usize).ok_or("usdc: path jump overflow")?;
                        stack.push((sib, parent));
                    }
                    parent = pi;
                }
                if !has_child && !has_sibling {
                    break;
                }
                i += 1;
            }
        }
        self.paths = paths.into_iter().map(|p| p.and_then(|s| SdfPath::new(s).ok())).collect();
        Ok(())
    }

    fn token(&self, idx: u32) -> Result<&str, String> {
        self.tokens.get(idx as usize).map(String::as_str).ok_or_else(|| "usdc: token index out of range".to_string())
    }

    fn string(&self, idx: u32) -> Result<&str, String> {
        let t = *self.strings.get(idx as usize).ok_or("usdc: string index out of range")?;
        self.token(t)
    }

    fn path(&self, idx: u32) -> Result<Result<SdfPath, NoPath>, String> {
        match self.paths.get(idx as usize) {
            Some(Some(p)) => Ok(Ok(p.clone())),
            Some(None) => Ok(Err(NoPath)),
            None => Err("usdc: path index out of range".into()),
        }
    }

    fn older_than(&self, minor: u8) -> bool {
        self.version.0 == 0 && self.version.1 < minor
    }

    /// Element count and data cursor of an array value (`None` for the empty array).
    fn array_header(&self, payload: u64) -> Result<Option<(usize, Cur<'a>)>, String> {
        if payload == 0 {
            return Ok(None);
        }
        let mut cur = Cur::at(self.b, payload)?;
        if self.older_than(5) {
            // Legacy rank word (always 1).
            cur.u32()?;
        }
        let n = if self.older_than(7) { cur.u32()? as usize } else { cur.count()? };
        Ok(Some((n, cur)))
    }

    /// `n` fixed-size elements of `size` bytes, checked against the file before any allocation.
    fn raw_elems(&mut self, cur: &mut Cur<'a>, n: usize, size: usize) -> Result<&'a [u8], String> {
        let total = n.checked_mul(size).ok_or("usdc: array size overflow")?;
        let raw = cur.take(total)?;
        self.charge(total)?;
        Ok(raw)
    }

    fn u32_elems(&mut self, cur: &mut Cur<'a>, n: usize) -> Result<Vec<u32>, String> {
        let raw = self.raw_elems(cur, n, 4)?;
        Ok(raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }

    /// A `u64`-counted vector of indices.
    fn index_vector(&mut self, cur: &mut Cur<'a>) -> Result<Vec<u32>, String> {
        let n = cur.count()?;
        self.u32_elems(cur, n)
    }

    fn string_list(&mut self, idx: &[u32], via_strings: bool) -> Result<Vec<String>, String> {
        let mut out = Vec::with_capacity(idx.len());
        for &i in idx {
            let s = if via_strings { self.string(i)? } else { self.token(i)? }.to_string();
            self.charge(s.len() + std::mem::size_of::<String>())?;
            out.push(s);
        }
        Ok(out)
    }

    fn path_list(&mut self, idx: &[u32]) -> Result<Result<Vec<SdfPath>, NoPath>, String> {
        let mut out = Vec::with_capacity(idx.len());
        for &i in idx {
            match self.path(i)? {
                Ok(p) => {
                    self.charge(p.as_str().len() + std::mem::size_of::<SdfPath>())?;
                    out.push(p);
                }
                Err(e) => return Ok(Err(e)),
            }
        }
        Ok(Ok(out))
    }

    fn float_array<const N: usize, T: Copy>(
        &mut self,
        rep: u64,
        from_bytes: fn([u8; N]) -> T,
        from_int: fn(i32) -> T,
    ) -> Result<Vec<T>, String> {
        let Some((n, mut cur)) = self.array_header(rep & PAYLOAD_MASK)? else {
            return Ok(Vec::new());
        };
        if rep & FLAG_COMPRESSED == 0 {
            let raw = self.raw_elems(&mut cur, n, N)?;
            return Ok(raw.chunks_exact(N).map(|c| from_bytes(to_arr(c))).collect());
        }
        match cur.u8()? {
            b'i' => Ok(self.ints32(&mut cur, n)?.into_iter().map(from_int).collect()),
            b't' => {
                let lut_n = cur.u32()? as usize;
                let lut_raw = self.raw_elems(&mut cur, lut_n, N)?;
                let lut: Vec<T> = lut_raw.chunks_exact(N).map(|c| from_bytes(to_arr(c))).collect();
                let idx = self.ints32(&mut cur, n)?;
                idx.into_iter()
                    .map(|i| lut.get(i as u32 as usize).copied().ok_or_else(|| "usdc: lookup index out of range".to_string()))
                    .collect()
            }
            _ => Err("usdc: unknown compressed float array encoding".into()),
        }
    }

    /// Uncompressed array of fixed-size elements.
    fn pod_array<const N: usize, T>(&mut self, rep: u64, from_bytes: fn([u8; N]) -> T) -> Result<Vec<T>, String> {
        let Some((n, mut cur)) = self.array_header(rep & PAYLOAD_MASK)? else {
            return Ok(Vec::new());
        };
        if rep & FLAG_COMPRESSED != 0 {
            return Err("usdc: compressed flag on an array type that cannot be compressed".into());
        }
        let raw = self.raw_elems(&mut cur, n, N)?;
        Ok(raw.chunks_exact(N).map(|c| from_bytes(to_arr(c))).collect())
    }

    fn index_array(&mut self, rep: u64) -> Result<Vec<u32>, String> {
        self.pod_array::<4, u32>(rep, u32::from_le_bytes)
    }

    fn array(&mut self, t: u8, rep: u64) -> Result<Value, String> {
        Ok(match t {
            ty::BOOL => Value::BoolArray(self.pod_array::<1, bool>(rep, |b| b[0] != 0)?),
            ty::INT => {
                if rep & FLAG_COMPRESSED != 0 {
                    match self.array_header(rep & PAYLOAD_MASK)? {
                        Some((n, mut cur)) => Value::IntArray(self.ints32(&mut cur, n)?),
                        None => Value::IntArray(Vec::new()),
                    }
                } else {
                    Value::IntArray(self.pod_array::<4, i32>(rep, i32::from_le_bytes)?)
                }
            }
            ty::FLOAT => Value::FloatArray(self.float_array::<4, f32>(rep, f32::from_le_bytes, |i| i as f32)?),
            ty::DOUBLE => Value::DoubleArray(self.float_array::<8, f64>(rep, f64::from_le_bytes, f64::from)?),
            ty::STRING => {
                let idx = self.index_array(rep)?;
                Value::StringArray(self.string_list(&idx, true)?)
            }
            ty::TOKEN => {
                let idx = self.index_array(rep)?;
                Value::TokenArray(self.string_list(&idx, false)?)
            }
            ty::ASSET => {
                let idx = self.index_array(rep)?;
                Value::AssetArray(self.string_list(&idx, true)?)
            }
            ty::MATRIX4D => Value::Matrix4dArray(self.pod_array::<128, [f64; 16]>(rep, f64s)?),
            ty::VEC2F => Value::Vec2fArray(self.pod_array::<8, [f32; 2]>(rep, f32s)?),
            ty::VEC3F => Value::Vec3fArray(self.pod_array::<12, [f32; 3]>(rep, f32s)?),
            ty::VEC4F => Value::Vec4fArray(self.pod_array::<16, [f32; 4]>(rep, f32s)?),
            ty::VEC2D => Value::Vec2dArray(self.pod_array::<16, [f64; 2]>(rep, f64s)?),
            ty::VEC3D => Value::Vec3dArray(self.pod_array::<24, [f64; 3]>(rep, f64s)?),
            _ => Value::Unsupported(format!("{}[]", type_name(t))),
        })
    }

    /// Raw bytes of a fixed-size scalar stored at the payload offset.
    fn at_offset<const N: usize>(&self, payload: u64) -> Result<[u8; N], String> {
        Cur::at(self.b, payload)?.arr::<N>()
    }

    /// Float vector: inlined as `i8` components, otherwise stored at the offset.
    fn vecf<const D: usize, const N: usize>(&self, rep: u64) -> Result<[f32; D], String> {
        if rep & FLAG_INLINED != 0 {
            let b = (rep as u32).to_le_bytes();
            Ok(std::array::from_fn(|i| f32::from(b[i] as i8)))
        } else {
            Ok(f32s(self.at_offset::<N>(rep & PAYLOAD_MASK)?))
        }
    }

    fn vecd<const D: usize, const N: usize>(&self, rep: u64) -> Result<[f64; D], String> {
        if rep & FLAG_INLINED != 0 {
            let b = (rep as u32).to_le_bytes();
            Ok(std::array::from_fn(|i| f64::from(b[i] as i8)))
        } else {
            Ok(f64s(self.at_offset::<N>(rep & PAYLOAD_MASK)?))
        }
    }

    fn veci<const D: usize, const N: usize>(&self, rep: u64) -> Result<[i32; D], String> {
        if rep & FLAG_INLINED != 0 {
            let b = (rep as u32).to_le_bytes();
            Ok(std::array::from_fn(|i| i32::from(b[i] as i8)))
        } else {
            let raw = self.at_offset::<N>(rep & PAYLOAD_MASK)?;
            Ok(std::array::from_fn(|i| i32::from_le_bytes(to_arr(&raw[i * 4..i * 4 + 4]))))
        }
    }

    /// Non-inlined types may still carry the inlined flag with a zero payload (= empty).
    fn expect_offset(rep: u64, what: &str) -> Result<Option<u64>, String> {
        if rep & FLAG_INLINED != 0 {
            if rep & 0xFFFF_FFFF != 0 {
                return Err(format!("usdc: {what} cannot be inlined"));
            }
            return Ok(None);
        }
        Ok(Some(rep & PAYLOAD_MASK))
    }

    fn list_op_indices(&mut self, rep: u64, what: &str) -> Result<ListOp<u32>, String> {
        let Some(offset) = Self::expect_offset(rep, what)? else {
            return Ok(ListOp::default());
        };
        let mut cur = Cur::at(self.b, offset)?;
        let header = cur.u8()?;
        let mut op = ListOp::default();
        if header & 0x02 != 0 {
            op.explicit = Some(self.index_vector(&mut cur)?);
        } else if header & 0x01 != 0 {
            op.explicit = Some(Vec::new());
        }
        if header & 0x04 != 0 {
            op.added = self.index_vector(&mut cur)?;
        }
        if header & 0x20 != 0 {
            op.prepended = self.index_vector(&mut cur)?;
        }
        if header & 0x40 != 0 {
            op.appended = self.index_vector(&mut cur)?;
        }
        if header & 0x08 != 0 {
            op.deleted = self.index_vector(&mut cur)?;
        }
        if header & 0x10 != 0 {
            op.ordered = self.index_vector(&mut cur)?;
        }
        Ok(op)
    }

    fn map_list_op<T>(
        &mut self,
        op: ListOp<u32>,
        mut f: impl FnMut(&mut Self, &[u32]) -> Result<Result<Vec<T>, NoPath>, String>,
    ) -> Result<Result<ListOp<T>, NoPath>, String> {
        macro_rules! conv {
            ($v:expr) => {
                match f(self, $v)? {
                    Ok(v) => v,
                    Err(e) => return Ok(Err(e)),
                }
            };
        }
        let explicit = match &op.explicit {
            Some(v) => Some(conv!(v)),
            None => None,
        };
        Ok(Ok(ListOp {
            explicit,
            added: conv!(&op.added),
            prepended: conv!(&op.prepended),
            appended: conv!(&op.appended),
            deleted: conv!(&op.deleted),
            ordered: conv!(&op.ordered),
        }))
    }

    /// Read the value representation that an `i64` relative offset at `cur` points to;
    /// leaves `cur` just after that representation.
    fn indirect_rep(cur: &mut Cur<'a>) -> Result<u64, String> {
        let start = cur.pos as i64;
        let rel = cur.i64()?;
        let target = start.checked_add(rel).ok_or("usdc: value offset overflow")?;
        if target < 0 {
            return Err("usdc: value offset before start of file".into());
        }
        *cur = Cur::at(cur.b, target as u64)?;
        cur.u64()
    }

    fn dictionary(&mut self, rep: u64, depth: u32) -> Result<Value, String> {
        let Some(offset) = Self::expect_offset(rep, "dictionary")? else {
            return Ok(Value::Dictionary(Vec::new()));
        };
        let mut cur = Cur::at(self.b, offset)?;
        let n = cur.count()?;
        if n > cur.remaining() / 20 {
            return Err("usdc: dictionary size past end of file".into());
        }
        let mut items: Vec<(String, Value)> = Vec::with_capacity(n);
        let mut seen: HashSet<u32> = HashSet::new();
        for _ in 0..n {
            let key_idx = cur.u32()?;
            let key = self.string(key_idx)?.to_string();
            self.charge(key.len() + 64)?;
            let inner = Self::indirect_rep(&mut cur)?;
            let value = self.unpack(inner, depth + 1)?;
            if seen.insert(key_idx) {
                items.push((key, value));
            } else if let Some(slot) = items.iter_mut().find(|(k, _)| *k == key) {
                // Duplicate key: the last value wins (core spec, permissive reading).
                slot.1 = value;
            }
        }
        Ok(Value::Dictionary(items))
    }

    /// Decode one value representation.
    fn unpack(&mut self, rep: u64, depth: u32) -> Result<Value, String> {
        if depth > MAX_DEPTH {
            return Err("usdc: values nested too deeply".into());
        }
        self.charge(32)?;
        let t = ((rep >> 48) & 0xFF) as u8;
        let inlined = rep & FLAG_INLINED != 0;
        let payload = rep & PAYLOAD_MASK;
        let low = rep as u32;
        if rep & FLAG_ARRAY != 0 {
            return self.array(t, rep);
        }
        Ok(match t {
            ty::BOOL => Value::Bool(if inlined { low != 0 } else { self.at_offset::<1>(payload)?[0] != 0 }),
            ty::UCHAR => Value::UChar(if inlined { low as u8 } else { self.at_offset::<1>(payload)?[0] }),
            ty::INT => Value::Int(if inlined { low as i32 } else { i32::from_le_bytes(self.at_offset(payload)?) }),
            ty::UINT => Value::UInt(if inlined { low } else { u32::from_le_bytes(self.at_offset(payload)?) }),
            ty::INT64 => {
                Value::Int64(if inlined { i64::from(low as i32) } else { i64::from_le_bytes(self.at_offset(payload)?) })
            }
            ty::UINT64 => {
                Value::UInt64(if inlined { u64::from(low) } else { u64::from_le_bytes(self.at_offset(payload)?) })
            }
            ty::HALF => Value::Half(if inlined { low as u16 } else { u16::from_le_bytes(self.at_offset(payload)?) }),
            ty::FLOAT => {
                Value::Float(if inlined { f32::from_bits(low) } else { f32::from_le_bytes(self.at_offset(payload)?) })
            }
            ty::DOUBLE => Value::Double(if inlined {
                f64::from(f32::from_bits(low))
            } else {
                f64::from_le_bytes(self.at_offset(payload)?)
            }),
            ty::STRING => {
                let idx = if inlined { low } else { u32::from_le_bytes(self.at_offset(payload)?) };
                let s = self.string(idx)?.to_string();
                self.charge(s.len())?;
                Value::String(s)
            }
            ty::TOKEN => {
                let idx = if inlined { low } else { u32::from_le_bytes(self.at_offset(payload)?) };
                let s = self.token(idx)?.to_string();
                self.charge(s.len())?;
                Value::Token(s)
            }
            ty::ASSET => {
                // Inlined: a token index. At an offset: a string index.
                let s = if inlined {
                    self.token(low)?.to_string()
                } else {
                    self.string(u32::from_le_bytes(self.at_offset(payload)?))?.to_string()
                };
                self.charge(s.len())?;
                Value::Asset(s)
            }
            ty::MATRIX4D => {
                if inlined {
                    let b = low.to_le_bytes();
                    let mut m = [0.0f64; 16];
                    for i in 0..4 {
                        m[i * 5] = f64::from(b[i] as i8);
                    }
                    Value::Matrix4d(m)
                } else {
                    Value::Matrix4d(f64s(self.at_offset::<128>(payload)?))
                }
            }
            ty::QUATD => match Self::expect_offset(rep, "quatd")? {
                Some(o) => Value::Quatd(f64s(self.at_offset::<32>(o)?)),
                None => Value::Quatd([0.0; 4]),
            },
            ty::QUATF => match Self::expect_offset(rep, "quatf")? {
                Some(o) => Value::Quatf(f32s(self.at_offset::<16>(o)?)),
                None => Value::Quatf([0.0; 4]),
            },
            ty::VEC2D => Value::Vec2d(self.vecd::<2, 16>(rep)?),
            ty::VEC3D => Value::Vec3d(self.vecd::<3, 24>(rep)?),
            ty::VEC4D => Value::Vec4d(self.vecd::<4, 32>(rep)?),
            ty::VEC2F => Value::Vec2f(self.vecf::<2, 8>(rep)?),
            ty::VEC3F => Value::Vec3f(self.vecf::<3, 12>(rep)?),
            ty::VEC4F => Value::Vec4f(self.vecf::<4, 16>(rep)?),
            ty::VEC2I => Value::Vec2i(self.veci::<2, 8>(rep)?),
            ty::VEC3I => Value::Vec3i(self.veci::<3, 12>(rep)?),
            ty::VEC4I => Value::Vec4i(self.veci::<4, 16>(rep)?),
            ty::DICTIONARY => self.dictionary(rep, depth)?,
            ty::TOKEN_LIST_OP => {
                let op = self.list_op_indices(rep, "TokenListOp")?;
                match self.map_list_op(op, |r, idx| r.string_list(idx, false).map(Ok))? {
                    Ok(op) => Value::TokenListOp(op),
                    Err(NoPath) => Value::Unsupported(type_name(t).into()),
                }
            }
            ty::STRING_LIST_OP => {
                let op = self.list_op_indices(rep, "StringListOp")?;
                match self.map_list_op(op, |r, idx| r.string_list(idx, true).map(Ok))? {
                    Ok(op) => Value::StringListOp(op),
                    Err(NoPath) => Value::Unsupported(type_name(t).into()),
                }
            }
            ty::PATH_LIST_OP => {
                let op = self.list_op_indices(rep, "PathListOp")?;
                match self.map_list_op(op, |r, idx| r.path_list(idx))? {
                    Ok(op) => Value::PathListOp(op),
                    Err(NoPath) => Value::Unsupported(type_name(t).into()),
                }
            }
            ty::PATH_VECTOR => match Self::expect_offset(rep, "PathVector")? {
                Some(o) => {
                    let mut cur = Cur::at(self.b, o)?;
                    let idx = self.index_vector(&mut cur)?;
                    match self.path_list(&idx)? {
                        Ok(v) => Value::PathVector(v),
                        Err(NoPath) => Value::Unsupported(type_name(t).into()),
                    }
                }
                None => Value::PathVector(Vec::new()),
            },
            ty::TOKEN_VECTOR => match Self::expect_offset(rep, "TokenVector")? {
                Some(o) => {
                    let mut cur = Cur::at(self.b, o)?;
                    let idx = self.index_vector(&mut cur)?;
                    Value::TokenVector(self.string_list(&idx, false)?)
                }
                None => Value::TokenVector(Vec::new()),
            },
            ty::SPECIFIER => {
                let v = if inlined { low } else { u32::from_le_bytes(self.at_offset(payload)?) };
                match v {
                    0 => Value::Specifier(Specifier::Def),
                    1 => Value::Specifier(Specifier::Over),
                    2 => Value::Specifier(Specifier::Class),
                    _ => Value::Unsupported(type_name(t).into()),
                }
            }
            ty::PERMISSION => {
                let v = if inlined { low } else { u32::from_le_bytes(self.at_offset(payload)?) };
                match u8::try_from(v) {
                    Ok(p) => Value::Permission(p),
                    Err(_) => Value::Unsupported(type_name(t).into()),
                }
            }
            ty::VARIABILITY => {
                let v = if inlined { low } else { u32::from_le_bytes(self.at_offset(payload)?) };
                match v {
                    0 => Value::Variability(Variability::Varying),
                    1 => Value::Variability(Variability::Uniform),
                    _ => Value::Unsupported(type_name(t).into()),
                }
            }
            ty::VALUE_BLOCK => Value::ValueBlock,
            ty::VALUE => match Self::expect_offset(rep, "Value")? {
                Some(o) => {
                    let mut cur = Cur::at(self.b, o)?;
                    let inner = Self::indirect_rep(&mut cur)?;
                    self.unpack(inner, depth + 1)?
                }
                None => Value::Unsupported(type_name(t).into()),
            },
            _ => Value::Unsupported(type_name(t).into()),
        })
    }
}

fn type_name(t: u8) -> &'static str {
    TYPE_NAMES.get(t as usize).copied().unwrap_or("Unknown")
}

fn to_arr<const N: usize>(s: &[u8]) -> [u8; N] {
    let mut a = [0u8; N];
    a.copy_from_slice(&s[..N]);
    a
}

fn f32s<const D: usize, const N: usize>(raw: [u8; N]) -> [f32; D] {
    std::array::from_fn(|i| f32::from_le_bytes(to_arr(&raw[i * 4..i * 4 + 4])))
}

fn f64s<const D: usize, const N: usize>(raw: [u8; N]) -> [f64; D] {
    std::array::from_fn(|i| f64::from_le_bytes(to_arr(&raw[i * 8..i * 8 + 8])))
}

/// Append a path element to `base`. `property` elements join with `.`; variant selections
/// (`{set=sel}`), relationship targets (`[/path]`) and relational attributes (`.name`) attach
/// directly, as do prim children of the root and of a variant selection.
pub(crate) fn join_path(base: &str, elem: &str, property: bool) -> String {
    let mut s = String::with_capacity(base.len() + elem.len() + 1);
    s.push_str(base);
    if property {
        s.push('.');
    } else if !(elem.starts_with(['{', '[', '.']) || base.ends_with(['/', '}'])) {
        s.push('/');
    }
    s.push_str(elem);
    s
}

/// Read a crate file into a [`Layer`].
pub fn read_usdc(bytes: &[u8]) -> Result<Layer, String> {
    let info = crate_info(bytes)?;
    let (major, minor, _) = info.version;
    if major != 0 || !(4..=13).contains(&minor) {
        return Err(format!(
            "usdc: unsupported crate version {}.{}.{} (supported: 0.4.0 to 0.13.x)",
            info.version.0, info.version.1, info.version.2
        ));
    }
    let mut r = Reader {
        b: bytes,
        version: info.version,
        budget: bytes.len().saturating_mul(64).saturating_add(16 << 20),
        tokens: Vec::new(),
        strings: Vec::new(),
        fields: Vec::new(),
        fieldsets: Vec::new(),
        paths: Vec::new(),
    };
    if let Some(cur) = r.section(&info, "TOKENS")? {
        r.read_tokens(cur)?;
    }
    if let Some(cur) = r.section(&info, "STRINGS")? {
        r.read_strings(cur)?;
    }
    if let Some(cur) = r.section(&info, "FIELDS")? {
        r.read_fields(cur)?;
    }
    if let Some(cur) = r.section(&info, "FIELDSETS")? {
        r.read_fieldsets(cur)?;
    }
    if let Some(cur) = r.section(&info, "PATHS")? {
        r.read_paths(cur)?;
    }
    let mut specs: BTreeMap<SdfPath, Spec> = BTreeMap::new();
    if let Some(mut cur) = r.section(&info, "SPECS")? {
        let n = cur.count()?;
        let path_idx = r.ints32(&mut cur, n)?;
        let set_idx = r.ints32(&mut cur, n)?;
        let forms = r.ints32(&mut cur, n)?;
        for i in 0..n {
            let path = match r.path(path_idx[i] as u32)? {
                Ok(p) => p,
                Err(NoPath) => return Err("usdc: spec with an empty or invalid path".into()),
            };
            let mut spec = Spec::new(spec_type_from_code(forms[i] as u32));
            let mut seen: HashSet<u32> = HashSet::new();
            let mut at = set_idx[i] as u32 as usize;
            loop {
                let f = *r.fieldsets.get(at).ok_or("usdc: field set runs past the field set table")?;
                if f == u32::MAX {
                    break;
                }
                at += 1;
                let (name_idx, rep) = *r.fields.get(f as usize).ok_or("usdc: field index out of range")?;
                if !seen.insert(name_idx) {
                    continue;
                }
                let name = r.token(name_idx)?.to_string();
                r.charge(name.len() + 64)?;
                let value = r.unpack(rep, 0)?;
                spec.fields.push((name, value));
            }
            if specs.insert(path, spec).is_some() {
                return Err("usdc: two specs share one path".into());
            }
        }
    }
    Ok(Layer { specs })
}
