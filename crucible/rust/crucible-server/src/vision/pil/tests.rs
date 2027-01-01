//! Tests of the libImaging pieces that the fixture tests in vision/tests.rs do not isolate: the zlib FFI calls, the
//! bomb check and the resample and convert rules.
use super::zlib::{crc32, decompress_bounded, Bounded, Inflater};
use super::*;

mod canvas;
mod input;

fn sample_bytes(size: usize) -> Vec<u8> {
    (0..size).map(|i| (i * 167 + i / 251 * 13 + 5) as u8).collect()
}

#[test]
fn crc32_is_the_zlib_value() {
    assert_eq!(crc32(0, b"123456789"), 0xCBF4_3926);
    assert_eq!(crc32(crc32(0, b"1234"), b"56789"), 0xCBF4_3926);
    assert_eq!(crc32(0, b""), 0);
}

// zlib.compress(b"hello hello hello hello")
const HELLO: &[u8] = &[120, 156, 203, 72, 205, 201, 201, 87, 200, 64, 39, 1, 104, 3, 8, 177];

#[test]
fn inflater_and_bounded_decompress() {
    let mut stream = Inflater::new().expect("zlib stream");
    let mut out = [0u8; 64];
    let (_, used, made) = stream.inflate(HELLO, &mut out, true);
    assert_eq!((used, &out[..made]), (HELLO.len(), b"hello hello hello hello".as_slice()));
    assert!(matches!(decompress_bounded(HELLO, 100), Bounded::Data(d) if d == b"hello hello hello hello"));
    assert!(matches!(decompress_bounded(HELLO, 5), Bounded::TooLarge));
    assert!(matches!(decompress_bounded(b"\x00\x01garbage", 100), Bounded::Error));
}

#[test]
fn open_refuses_a_decompression_bomb_and_unknown_data() {
    // A PNG header of 6000x6000 pixels (36,000,000): more than twice the limit is a bomb, as in Image._decompression_bomb_check.
    let chunk = |id: &[u8], data: &[u8]| {
        let mut out = (data.len() as u32).to_be_bytes().to_vec();
        out.extend_from_slice(id);
        out.extend_from_slice(data);
        out.extend_from_slice(&crc32(crc32(0, id), data).to_be_bytes());
        out
    };
    let ihdr = [&6000u32.to_be_bytes()[..], &6000u32.to_be_bytes()[..], &[8, 2, 0, 0, 0]].concat();
    let png =
        [&b"\x89PNG\r\n\x1a\n"[..], &chunk(b"IHDR", &ihdr), &chunk(b"IDAT", HELLO), &chunk(b"IEND", b"")].concat();
    assert_eq!(open(&png, 17_999_999).err(), Some(PilError::Bomb));
    assert!(open(&png, 18_000_000).is_ok());
    assert!(matches!(open(b"not an image", 1000).err(), Some(PilError::Fail(_))));
}

#[test]
fn resize_keeps_a_flat_image_flat() {
    let mut im = Im::new(Mode::Rgb, 13, 9).expect("image");
    for pixel in im.data.chunks_mut(4) {
        pixel[..3].copy_from_slice(&[200, 30, 60]);
    }
    let out = resample::resize_bicubic(&im, 40, 27).expect("resize");
    assert_eq!((out.xsize, out.ysize), (40, 27));
    assert!(convert::rgb_bytes(&out).chunks(3).all(|p| p == [200, 30, 60]));
}

#[test]
fn transparent_pixels_go_onto_white() {
    let mut im = Im::new(Mode::Rgba, 2, 1).expect("image");
    im.data.copy_from_slice(&[10, 20, 30, 0, 10, 20, 30, 255]);
    let white = convert::composite_on_white(&im).expect("composite");
    assert_eq!(convert::rgb_bytes(&convert::convert(&white, Mode::Rgb).expect("rgb")), vec![255, 255, 255, 10, 20, 30]);
}

fn png_chunk(id: &[u8], data: &[u8]) -> Vec<u8> {
    let mut out = (data.len() as u32).to_be_bytes().to_vec();
    out.extend_from_slice(id);
    out.extend_from_slice(data);
    out.extend_from_slice(&crc32(crc32(0, id), data).to_be_bytes());
    out
}

/// Valid uncompressed zlib stream (RFC 1950 + RFC 1951 stored blocks + Adler-32), zero external deps.
fn zlib_stored(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78u8, 0x01u8];
    let mut offset = 0usize;
    loop {
        let len = (data.len() - offset).min(65_535);
        let is_final = offset + len == data.len();
        out.push(u8::from(is_final));
        let len16 = len as u16;
        out.extend_from_slice(&len16.to_le_bytes());
        out.extend_from_slice(&(!len16).to_le_bytes());
        out.extend_from_slice(&data[offset..offset + len]);
        offset += len;
        if is_final {
            break;
        }
    }
    let (mut s1, mut s2) = (1u32, 0u32);
    for &b in data {
        s1 = (s1 + u32::from(b)) % 65_521;
        s2 = (s2 + s1) % 65_521;
    }
    out.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());
    out
}

/// The Adam7 passes of the PNG specification: the first column and row, then the steps between columns and rows.
const ADAM7: [(usize, usize, usize, usize); 7] =
    [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)];

/// A PNG with the raw samples of `pixel` ("bits" bits, in the low end of the number).
fn png_of(size: (usize, usize), depth: u8, color: u8, interlaced: bool, pixel: impl Fn(usize, usize) -> u64) -> Vec<u8> {
    let channels = [1, 0, 3, 1, 2, 0, 4][usize::from(color)];
    let bits = usize::from(depth) * channels;
    let passes = if interlaced { &ADAM7[..] } else { &[(0, 0, 1, 1)] };
    let mut raw = vec![];
    for &(left, top, right, down) in passes {
        for y in (top..size.1).step_by(down).filter(|_| left < size.0) {
            raw.push(0);
            let mut row = vec![];
            for x in (left..size.0).step_by(right) {
                row.extend((0..bits).rev().map(|bit| pixel(x, y) >> bit & 1));
            }
            raw.extend(
                row.chunks(8)
                    .map(|byte| byte.iter().enumerate().fold(0, |out, (i, bit)| out | (*bit as u8) << (7 - i))),
            );
        }
    }
    let ihdr =
        [&(size.0 as u32).to_be_bytes()[..], &(size.1 as u32).to_be_bytes(), &[depth, color, 0, 0, u8::from(interlaced)]];
    let palette: Vec<u8> = (0..3usize << depth.min(8)).map(|i| (i * 37) as u8).collect();
    let palette = if color == 3 { png_chunk(b"PLTE", &palette) } else { vec![] };
    [
        &b"\x89PNG\r\n\x1a\n"[..],
        &png_chunk(b"IHDR", &ihdr.concat()),
        &palette,
        &png_chunk(b"IDAT", &zlib_stored(&raw)),
        &png_chunk(b"IEND", b""),
    ]
    .concat()
}

/// One image has the same pixels with and without the seven passes, for each color type, depth and narrow width.
#[test]
fn an_interlaced_png_equals_the_same_image_in_rows() {
    let formats =
        [(0, &[1, 2, 4, 8, 16][..]), (2, &[8, 16][..]), (3, &[1, 2, 4, 8][..]), (4, &[8, 16][..]), (6, &[8, 16][..])];
    for (color, depths) in formats {
        for &depth in depths {
            for size in (1..=17).flat_map(|w| [(w, 1), (w, 5), (w, 9)]).chain([(33, 16), (70, 8)]) {
                let pixel = |x: usize, y: usize| ((x + 131 * y + 1) as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                let load =
                    |interlaced| open(&png_of(size, depth, color, interlaced, pixel), 1 << 20).unwrap().load().unwrap();
                assert_eq!(load(true), load(false), "color type {color}, depth {depth}, size {size:?}");
            }
        }
    }
}
