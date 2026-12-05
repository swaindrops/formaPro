//! USDZ package writer and minimal reader (USD Core Specification v1.1.0, "## Package").
//!
//! Writer: zip32, every entry STORED (no compression, no encryption), each entry's data starts
//! at a multiple of 64 bytes (padding goes into the local header extra field, id `0x1986`),
//! fixed DOS timestamp 1980-01-01 00:00 for determinism, no archive comment, the end of
//! central directory record at the very end. The first entry is the root layer.
//!
//! Reader: [`UsdzArchive::open`] parses the central directory and refuses zip64, encrypted and
//! compressed entries. It never panics on malformed input; misaligned entries are accepted
//! and reported through [`UsdzEntry::aligned`] / [`UsdzArchive::check_alignment`].

use crate::export::zip_crc32;

const LOCAL_SIG: u32 = 0x0403_4b50;
const CENTRAL_SIG: u32 = 0x0201_4b50;
const EOCD_SIG: u32 = 0x0605_4b50;
const ZIP64_LOCATOR_SIG: u32 = 0x0706_4b50;
const PAD_EXTRA_ID: u16 = 0x1986;
/// DOS date for 1980-01-01 (year 0, month 1, day 1).
const DOS_DATE: u16 = (1 << 5) | 1;
const DOS_TIME: u16 = 0;
const ALIGN: usize = 64;

fn put16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Build a USDZ package from `(name, data)` entries in order (the first is the root layer).
pub fn write_usdz(entries: &[(String, &[u8])]) -> Result<Vec<u8>, String> {
    if entries.is_empty() {
        return Err("usdz needs at least one entry".into());
    }
    if entries.len() >= 0xFFFF {
        return Err("too many usdz entries for zip32".into());
    }
    let mut out = Vec::new();
    let mut central = Vec::new();
    for (name, data) in entries {
        if name.is_empty() || name.len() > 0xFFFF {
            return Err(format!("invalid usdz entry name '{name}'"));
        }
        let size = u32::try_from(data.len()).map_err(|_| format!("usdz entry '{name}' exceeds 4 GiB"))?;
        let offset = u32::try_from(out.len()).map_err(|_| "usdz package exceeds 4 GiB".to_string())?;
        let crc = zip_crc32(data);
        let flags: u16 = if name.is_ascii() { 0 } else { 1 << 11 };
        let unpadded = out.len() + 30 + name.len();
        let mut pad = (ALIGN - unpadded % ALIGN) % ALIGN;
        if pad != 0 && pad < 4 {
            pad += ALIGN;
        }
        put32(&mut out, LOCAL_SIG);
        put16(&mut out, 20);
        put16(&mut out, flags);
        put16(&mut out, 0);
        put16(&mut out, DOS_TIME);
        put16(&mut out, DOS_DATE);
        put32(&mut out, crc);
        put32(&mut out, size);
        put32(&mut out, size);
        put16(&mut out, name.len() as u16);
        put16(&mut out, pad as u16);
        out.extend_from_slice(name.as_bytes());
        if pad != 0 {
            put16(&mut out, PAD_EXTRA_ID);
            put16(&mut out, (pad - 4) as u16);
            out.resize(out.len() + pad - 4, 0);
        }
        debug_assert_eq!(out.len() % ALIGN, 0);
        out.extend_from_slice(data);

        put32(&mut central, CENTRAL_SIG);
        put16(&mut central, 20);
        put16(&mut central, 20);
        put16(&mut central, flags);
        put16(&mut central, 0);
        put16(&mut central, DOS_TIME);
        put16(&mut central, DOS_DATE);
        put32(&mut central, crc);
        put32(&mut central, size);
        put32(&mut central, size);
        put16(&mut central, name.len() as u16);
        put16(&mut central, 0);
        put16(&mut central, 0);
        put16(&mut central, 0);
        put16(&mut central, 0);
        put32(&mut central, 0);
        put32(&mut central, offset);
        central.extend_from_slice(name.as_bytes());
    }
    let cd_offset = u32::try_from(out.len()).map_err(|_| "usdz package exceeds 4 GiB".to_string())?;
    let cd_size = central.len() as u32;
    out.extend_from_slice(&central);
    if out.len() > u32::MAX as usize - 22 {
        return Err("usdz package exceeds 4 GiB".into());
    }
    put32(&mut out, EOCD_SIG);
    put16(&mut out, 0);
    put16(&mut out, 0);
    put16(&mut out, entries.len() as u16);
    put16(&mut out, entries.len() as u16);
    put32(&mut out, cd_size);
    put32(&mut out, cd_offset);
    put16(&mut out, 0);
    Ok(out)
}

/// One stored file inside a USDZ package.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UsdzEntry {
    pub name: String,
    /// Byte offset of the file data in the package.
    pub offset: usize,
    pub size: usize,
    /// CRC-32 recorded in the central directory.
    pub crc32: u32,
    /// True when `offset` is a multiple of 64.
    pub aligned: bool,
}

/// Read-only view of a USDZ package (borrowing the package bytes).
#[derive(Debug, Clone)]
pub struct UsdzArchive<'a> {
    bytes: &'a [u8],
    entries: Vec<UsdzEntry>,
}

fn rd16(b: &[u8], at: usize) -> Option<u16> {
    let s = b.get(at..at.checked_add(2)?)?;
    Some(u16::from_le_bytes([s[0], s[1]]))
}

fn rd32(b: &[u8], at: usize) -> Option<u32> {
    let s = b.get(at..at.checked_add(4)?)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

impl<'a> UsdzArchive<'a> {
    /// Parse a package. Errors on truncation, zip64, encrypted or compressed entries, and
    /// entries whose data lies outside the package.
    pub fn open(bytes: &'a [u8]) -> Result<Self, String> {
        let trunc = || "usdz: truncated or corrupt zip".to_string();
        if bytes.len() < 22 {
            return Err(trunc());
        }
        // The spec puts the EOCD at the very end; tolerate a trailing comment from other tools.
        let lowest = bytes.len().saturating_sub(22 + 0xFFFF);
        let mut eocd = None;
        let mut i = bytes.len() - 22;
        loop {
            if rd32(bytes, i) == Some(EOCD_SIG) {
                let clen = rd16(bytes, i + 20).ok_or_else(trunc)? as usize;
                if i + 22 + clen == bytes.len() {
                    eocd = Some(i);
                    break;
                }
            }
            if i == lowest {
                break;
            }
            i -= 1;
        }
        let eocd = eocd.ok_or("usdz: end of central directory not found")?;
        if eocd >= 20 && rd32(bytes, eocd - 20) == Some(ZIP64_LOCATOR_SIG) {
            return Err("usdz: zip64 archives are not allowed".into());
        }
        let disk = rd16(bytes, eocd + 4).ok_or_else(trunc)?;
        let cd_disk = rd16(bytes, eocd + 6).ok_or_else(trunc)?;
        let n_disk = rd16(bytes, eocd + 8).ok_or_else(trunc)?;
        let n = rd16(bytes, eocd + 10).ok_or_else(trunc)?;
        let cd_size = rd32(bytes, eocd + 12).ok_or_else(trunc)?;
        let cd_off = rd32(bytes, eocd + 16).ok_or_else(trunc)?;
        if n == 0xFFFF || n_disk == 0xFFFF || cd_size == u32::MAX || cd_off == u32::MAX {
            return Err("usdz: zip64 archives are not allowed".into());
        }
        if disk != 0 || cd_disk != 0 || n != n_disk {
            return Err("usdz: multi-disk zip archives are not supported".into());
        }
        let cd_off = cd_off as usize;
        let cd_end = cd_off.checked_add(cd_size as usize).ok_or_else(trunc)?;
        if cd_end > eocd {
            return Err(trunc());
        }
        let n = n as usize;
        if n > (cd_size as usize) / 46 {
            return Err(trunc());
        }
        let mut entries = Vec::with_capacity(n);
        let mut at = cd_off;
        for _ in 0..n {
            if rd32(bytes, at) != Some(CENTRAL_SIG) {
                return Err(trunc());
            }
            let flags = rd16(bytes, at + 8).ok_or_else(trunc)?;
            let method = rd16(bytes, at + 10).ok_or_else(trunc)?;
            let crc = rd32(bytes, at + 16).ok_or_else(trunc)?;
            let csize = rd32(bytes, at + 20).ok_or_else(trunc)?;
            let usize_ = rd32(bytes, at + 24).ok_or_else(trunc)?;
            let name_len = rd16(bytes, at + 28).ok_or_else(trunc)? as usize;
            let extra_len = rd16(bytes, at + 30).ok_or_else(trunc)? as usize;
            let comment_len = rd16(bytes, at + 32).ok_or_else(trunc)? as usize;
            let lho = rd32(bytes, at + 42).ok_or_else(trunc)?;
            let name_start = at + 46;
            let name_bytes = bytes.get(name_start..name_start + name_len).ok_or_else(trunc)?;
            let name = String::from_utf8_lossy(name_bytes).into_owned();
            if flags & 1 != 0 {
                return Err(format!("usdz: entry '{name}' is encrypted"));
            }
            if method != 0 {
                return Err(format!("usdz: entry '{name}' is compressed (method {method}); usdz requires STORED"));
            }
            if csize == u32::MAX || usize_ == u32::MAX || lho == u32::MAX {
                return Err("usdz: zip64 archives are not allowed".into());
            }
            if csize != usize_ {
                return Err(format!("usdz: entry '{name}' has mismatched sizes"));
            }
            let lho = lho as usize;
            if rd32(bytes, lho) != Some(LOCAL_SIG) {
                return Err(format!("usdz: bad local header for '{name}'"));
            }
            let lflags = rd16(bytes, lho + 6).ok_or_else(trunc)?;
            let lmethod = rd16(bytes, lho + 8).ok_or_else(trunc)?;
            if lflags & 1 != 0 || lmethod != 0 {
                return Err(format!("usdz: entry '{name}' is not STORED"));
            }
            let lname = rd16(bytes, lho + 26).ok_or_else(trunc)? as usize;
            let lextra = rd16(bytes, lho + 28).ok_or_else(trunc)? as usize;
            let offset = lho + 30 + lname + lextra;
            let size = csize as usize;
            let end = offset.checked_add(size).ok_or_else(trunc)?;
            if end > cd_off {
                return Err(format!("usdz: data of '{name}' lies outside the package"));
            }
            entries.push(UsdzEntry { name, offset, size, crc32: crc, aligned: offset % ALIGN == 0 });
            at = name_start + name_len + extra_len + comment_len;
            if at > cd_end {
                return Err(trunc());
            }
        }
        Ok(Self { bytes, entries })
    }

    /// Entries in central directory order.
    pub fn entries(&self) -> &[UsdzEntry] {
        &self.entries
    }

    /// The root layer entry (the first one).
    pub fn first(&self) -> Option<&UsdzEntry> {
        self.entries.first()
    }

    /// Bytes of an entry.
    pub fn data(&self, e: &UsdzEntry) -> &'a [u8] {
        self.bytes.get(e.offset..e.offset + e.size).unwrap_or(&[])
    }

    /// Bytes of the entry named `name`.
    pub fn get(&self, name: &str) -> Option<&'a [u8]> {
        self.entries.iter().find(|e| e.name == name).map(|e| self.data(e))
    }

    /// Err listing entries whose data is not 64-byte aligned.
    pub fn check_alignment(&self) -> Result<(), String> {
        let bad: Vec<&str> = self.entries.iter().filter(|e| !e.aligned).map(|e| e.name.as_str()).collect();
        if bad.is_empty() {
            Ok(())
        } else {
            Err(format!("usdz: entries not 64-byte aligned: {}", bad.join(", ")))
        }
    }

    /// Err listing entries whose CRC-32 does not match their data.
    pub fn verify_crc(&self) -> Result<(), String> {
        let bad: Vec<&str> = self
            .entries
            .iter()
            .filter(|e| zip_crc32(self.data(e)) != e.crc32)
            .map(|e| e.name.as_str())
            .collect();
        if bad.is_empty() {
            Ok(())
        } else {
            Err(format!("usdz: CRC mismatch: {}", bad.join(", ")))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_aligned() {
        let a = b"#usda 1.0\n".to_vec();
        let b = vec![7u8; 1000];
        let zip = write_usdz(&[("x.usda".into(), &a[..]), ("textures/abc.png".into(), &b[..])]).unwrap();
        let arc = UsdzArchive::open(&zip).unwrap();
        assert_eq!(arc.entries().len(), 2);
        assert_eq!(arc.first().unwrap().name, "x.usda");
        assert_eq!(arc.get("textures/abc.png").unwrap(), &b[..]);
        arc.check_alignment().unwrap();
        arc.verify_crc().unwrap();
    }
}
