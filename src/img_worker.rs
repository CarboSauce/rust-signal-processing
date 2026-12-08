use crate::AppWindow;
use kornia_image::{Image as KorniaImage, ImageSize};
use kornia_imgproc::features::{OrbDetector, OrbFeatures, OrbMatchConfig, match_orb_descriptors};
use plotters::prelude::*;
use slint::{Image, Rgba8Pixel, SharedPixelBuffer};
use std::sync::mpsc::{self, Sender};
use std::thread;

/// Pixel data can be moved safely between the Slint UI thread and the worker.
pub type PixelBuffer = SharedPixelBuffer<Rgba8Pixel>;

fn calculate_kmeans(input: PixelBuffer, k: usize, max_iterations: usize) -> Option<PixelBuffer> {
    if k == 0 || max_iterations == 0 {
        return None;
    }

    let width = input.width();
    let height = input.height();
    let pixels = input.as_slice();

    let n = pixels.len();

    if k > n {
        return None;
    }

    // Each pixel is represented as an RGB point.
    let points: Vec<[f64; 3]> = pixels
        .iter()
        .map(|p| [p.r as f64, p.g as f64, p.b as f64])
        .collect();

    // Squared Euclidean distance.
    fn distance(a: &[f64; 3], b: &[f64; 3]) -> f64 {
        (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)
    }

    // Initialize centroids using farthest-point selection.
    let mut centroids: Vec<[f64; 3]> = Vec::with_capacity(k);

    centroids.push(points[0]);

    while centroids.len() < k {
        let mut best_index = 0;
        let mut best_distance = -1.0;

        for (i, point) in points.iter().enumerate() {
            let nearest_distance = centroids
                .iter()
                .map(|c| distance(point, c))
                .fold(f64::INFINITY, f64::min);

            if nearest_distance > best_distance {
                best_distance = nearest_distance;
                best_index = i;
            }
        }

        centroids.push(points[best_index]);
    }

    // Cluster assignment for every pixel.
    let mut labels = vec![usize::MAX; n];

    for _ in 0..max_iterations {
        let mut changed = false;

        // STEP 1: Assign pixels to nearest centroid.
        for (i, point) in points.iter().enumerate() {
            let mut best_cluster = 0;
            let mut min_distance = f64::INFINITY;

            for (cluster, centroid) in centroids.iter().enumerate() {
                let d = distance(point, centroid);

                if d < min_distance {
                    min_distance = d;
                    best_cluster = cluster;
                }
            }

            if labels[i] != best_cluster {
                labels[i] = best_cluster;
                changed = true;
            }
        }

        // STEP 2: Calculate new centroid positions.
        let mut sums = vec![[0.0f64; 3]; k];
        let mut counts = vec![0usize; k];

        for (i, point) in points.iter().enumerate() {
            let cluster = labels[i];

            sums[cluster][0] += point[0];
            sums[cluster][1] += point[1];
            sums[cluster][2] += point[2];

            counts[cluster] += 1;
        }

        // STEP 3: Update centroids.
        for cluster in 0..k {
            if counts[cluster] > 0 {
                let count = counts[cluster] as f64;

                centroids[cluster] = [
                    sums[cluster][0] / count,
                    sums[cluster][1] / count,
                    sums[cluster][2] / count,
                ];
            }
        }

        // Stop when assignments no longer change.
        if !changed {
            break;
        }
    }

    // STEP 4: Generate segmented image.
    let mut output = SharedPixelBuffer::<Rgba8Pixel>::new(width, height);

    let dst = output.make_mut_slice();

    for i in 0..n {
        let centroid = centroids[labels[i]];

        dst[i] = Rgba8Pixel {
            r: centroid[0].round().clamp(0.0, 255.0) as u8,
            g: centroid[1].round().clamp(0.0, 255.0) as u8,
            b: centroid[2].round().clamp(0.0, 255.0) as u8,
            a: pixels[i].a,
        };
    }

    Some(output)
}

fn calculate_histogram(input: PixelBuffer) -> Option<PixelBuffer> {
    const WIDTH: u32 = 700;
    const HEIGHT: u32 = 600;

    let pixels = input.as_slice();

    // Calculate histograms.
    let mut red = [0u32; 256];
    let mut green = [0u32; 256];
    let mut blue = [0u32; 256];

    for pixel in pixels {
        red[pixel.r as usize] += 1;
        green[pixel.g as usize] += 1;
        blue[pixel.b as usize] += 1;
    }

    let max_count = *red.iter().chain(green.iter()).chain(blue.iter()).max()?;

    if max_count == 0 {
        return None;
    }

    // Plotters uses RGB format (3 bytes per pixel).
    let mut buffer = vec![255u8; (WIDTH * HEIGHT * 3) as usize];

    {
        let root = BitMapBackend::with_buffer(&mut buffer, (WIDTH, HEIGHT)).into_drawing_area();

        root.fill(&WHITE).ok()?;

        let panels = root.split_evenly((3, 1));

        let channels = [
            ("Red channel", &red, RED),
            ("Green channel", &green, GREEN),
            ("Blue channel", &blue, BLUE),
        ];

        for ((title, histogram, color), area) in channels.iter().zip(panels.iter()) {
            let mut chart = ChartBuilder::on(area)
                .caption(*title, 20)
                .margin(10)
                .x_label_area_size(30)
                .y_label_area_size(50)
                .build_cartesian_2d(0u32..255u32, 0u32..max_count)
                .ok()?;

            chart
                .configure_mesh()
                .x_desc("RGB intensity")
                .y_desc("Pixel count")
                .x_labels(16)
                .draw()
                .ok()?;

            chart
                .draw_series(
                    Histogram::vertical(&chart).style(color.filled()).data(
                        histogram
                            .iter()
                            .enumerate()
                            .map(|(x, count)| (x as u32, *count)),
                    ),
                )
                .ok()?;
        }

        root.present().ok()?;
    }

    // Convert RGB buffer to Slint RGBA image.
    let mut output = SharedPixelBuffer::<Rgba8Pixel>::new(WIDTH, HEIGHT);

    for (rgb, rgba) in buffer
        .as_chunks::<3>()
        .0
        .iter()
        .zip(output.make_mut_slice().iter_mut())
    {
        *rgba = Rgba8Pixel {
            r: rgb[0],
            g: rgb[1],
            b: rgb[2],
            a: 255,
        };
    }

    Some(output)
}

fn calculate_blp(input: PixelBuffer) -> Option<PixelBuffer> {
    let width = input.width();
    let height = input.height();

    if width < 3 || height < 3 {
        return None;
    }

    let src = input.as_slice();

    let mut output = SharedPixelBuffer::<Rgba8Pixel>::new(width, height);
    let dst = output.make_mut_slice();

    dst.fill(Rgba8Pixel {
        r: 0,
        g: 0,
        b: 0,
        a: 255,
    });

    // left, bottom-left, bottom, bottom-right,
    // right, top-right, top, top-left.
    let neighbors: [(i32, i32); 8] = [
        (-1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
        (1, 0),
        (1, -1),
        (0, -1),
        (-1, -1),
    ];

    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let index = (y * width + x) as usize;
            let center = src[index];

            let mut r = 0u8;
            let mut g = 0u8;
            let mut b = 0u8;

            for (bit, (dx, dy)) in neighbors.iter().enumerate() {
                let nx = (x as i32 + dx) as u32;
                let ny = (y as i32 + dy) as u32;

                let neighbor = src[(ny * width + nx) as usize];

                let mask = 1 << (7 - bit);

                if neighbor.r > center.r {
                    r |= mask;
                }

                if neighbor.g > center.g {
                    g |= mask;
                }

                if neighbor.b > center.b {
                    b |= mask;
                }
            }

            dst[index] = Rgba8Pixel { r, g, b, a: 255 };
        }
    }

    Some(output)
}

use kornia_imgproc::draw::{draw_line, draw_polygon};

// Precomputed unit octagon offsets for radius = 4 (avoids trig per keypoint)
const RING_OFFSETS: [(i64, i64); 8] = [
    (4, 0),
    (3, 3),
    (0, 4),
    (-3, 3),
    (-4, 0),
    (-3, -3),
    (0, -4),
    (3, -3),
];

fn rgba_to_gray_image(input: &PixelBuffer) -> Option<KorniaImage<u8, 1>> {
    let size = ImageSize {
        width: input.width() as usize,
        height: input.height() as usize,
    };
    let gray: Vec<u8> = input
        .as_slice()
        .iter()
        .map(|p| ((77u32 * p.r as u32 + 150u32 * p.g as u32 + 29u32 * p.b as u32 + 128) >> 8) as u8)
        .collect();
    KorniaImage::<u8, 1>::new(size, gray).ok()
}

fn copy_rgba_into_canvas(
    src: &PixelBuffer,
    dst: &mut [u8],
    dst_width: usize,
    offset_x: usize,
) {
    let src_w = src.width() as usize;
    let src_h = src.height() as usize;
    let src_pixels = src.as_slice();

    for y in 0..src_h {
        let src_row = &src_pixels[y * src_w..(y + 1) * src_w];
        let dst_row_start = (y * dst_width + offset_x) * 4;
        for (x, p) in src_row.iter().enumerate() {
            let idx = dst_row_start + x * 4;
            dst[idx] = p.r;
            dst[idx + 1] = p.g;
            dst[idx + 2] = p.b;
            dst[idx + 3] = p.a;
        }
    }
}

fn draw_orb_keypoints(
    draw_img: &mut KorniaImage<u8, 4>,
    features: &OrbFeatures,
    offset_x: i64,
) {
    let red = [255, 40, 40, 255];
    let yellow = [255, 230, 0, 255];

    for (point, angle) in features
        .keypoints_xy
        .iter()
        .zip(features.orientations.iter())
    {
        let x = point[0].round() as i64 + offset_x;
        let y = point[1].round() as i64;

        let ring: Vec<(i64, i64)> = RING_OFFSETS
            .iter()
            .map(|&(dx, dy)| (x + dx, y + dy))
            .collect();
        draw_polygon(draw_img, &ring, red, 1);

        let end_x = x + (angle.cos() * 11.0).round() as i64;
        let end_y = y + (angle.sin() * 11.0).round() as i64;
        draw_line(draw_img, (x, y), (end_x, end_y), yellow, 1);
    }
}

fn calculate_orb(input_a: PixelBuffer, input_b: PixelBuffer) -> Option<(PixelBuffer, String)> {
    let width_a = input_a.width();
    let height_a = input_a.height();
    let width_b = input_b.width();
    let height_b = input_b.height();

    if width_a < 32 || height_a < 32 || width_b < 32 || height_b < 32 {
        return None;
    }

    let gray_a = rgba_to_gray_image(&input_a)?;
    let gray_b = rgba_to_gray_image(&input_b)?;

    let detector = OrbDetector {
        n_keypoints: 800,
        ..Default::default()
    };
    let features_a = detector.detect_and_extract_u8(&gray_a).ok()?;
    let features_b = detector.detect_and_extract_u8(&gray_b).ok()?;

    let match_config = OrbMatchConfig {
        nn_ratio: 0.75,
        th_low: 64,
        check_orientation: true,
        ..Default::default()
    };
    let matches = match_orb_descriptors(
        &features_a.orientations,
        &features_a.descriptors,
        &features_b.orientations,
        &features_b.descriptors,
        match_config,
    );

    const GAP: u32 = 16;
    let out_width = width_a + GAP + width_b;
    let out_height = height_a.max(height_b);
    let out_size = ImageSize {
        width: out_width as usize,
        height: out_height as usize,
    };

    let mut rgba_bytes = vec![0u8; (out_width * out_height * 4) as usize];
    for chunk in rgba_bytes.chunks_exact_mut(4) {
        chunk[0] = 24;
        chunk[1] = 24;
        chunk[2] = 24;
        chunk[3] = 255;
    }

    let offset_b_x = (width_a + GAP) as usize;
    copy_rgba_into_canvas(&input_a, &mut rgba_bytes, out_width as usize, 0);
    copy_rgba_into_canvas(&input_b, &mut rgba_bytes, out_width as usize, offset_b_x);

    let mut draw_img = KorniaImage::<u8, 4>::new(out_size, rgba_bytes).ok()?;

    draw_orb_keypoints(&mut draw_img, &features_a, 0);
    draw_orb_keypoints(&mut draw_img, &features_b, offset_b_x as i64);

    let match_line_color = [0, 255, 100, 255];
    let match_ring_color = [0, 220, 255, 255];
    for &(idx_a, idx_b) in &matches {
        let pt_a = features_a.keypoints_xy[idx_a];
        let pt_b = features_b.keypoints_xy[idx_b];

        let ax = pt_a[0].round() as i64;
        let ay = pt_a[1].round() as i64;
        let bx = pt_b[0].round() as i64 + offset_b_x as i64;
        let by = pt_b[1].round() as i64;

        let ring_a: Vec<(i64, i64)> = RING_OFFSETS
            .iter()
            .map(|&(dx, dy)| (ax + dx, ay + dy))
            .collect();
        let ring_b: Vec<(i64, i64)> = RING_OFFSETS
            .iter()
            .map(|&(dx, dy)| (bx + dx, by + dy))
            .collect();
        draw_polygon(&mut draw_img, &ring_a, match_ring_color, 1);
        draw_polygon(&mut draw_img, &ring_b, match_ring_color, 1);
        draw_line(&mut draw_img, (ax, ay), (bx, by), match_line_color, 1);
    }

    let mut output = SharedPixelBuffer::<Rgba8Pixel>::new(out_width, out_height);
    let dst = output.make_mut_slice();
    for (dst_pixel, chunk) in dst.iter_mut().zip(draw_img.as_slice().chunks_exact(4)) {
        *dst_pixel = Rgba8Pixel {
            r: chunk[0],
            g: chunk[1],
            b: chunk[2],
            a: chunk[3],
        };
    }

    let summary = format!(
        "Keypoints A: {}, B: {} | Matches: {}",
        features_a.len(),
        features_b.len(),
        matches.len()
    );

    Some((output, summary))
}

enum ImageJob {
    Orb(PixelBuffer, PixelBuffer),
    Blp(PixelBuffer),
    Histogram(PixelBuffer),
    KMeans {
        image: PixelBuffer,
        clusters: usize,
        max_iterations: usize,
    },
}

#[derive(Clone)]
pub struct ImgWorker {
    sender: Sender<ImageJob>,
}

impl ImgWorker {
    pub fn new(ui: slint::Weak<AppWindow>) -> Self {
        let (sender, receiver) = mpsc::channel::<ImageJob>();

        thread::Builder::new()
            .name("image-processing-worker".into())
            .spawn(move || {
                // This loop runs for the lifetime of the worker.
                while let Ok(job) = receiver.recv() {
                    match job {
                        ImageJob::Orb(image_a, image_b) => {
                            if let Some((result, info)) = calculate_orb(image_a, image_b) {
                                let _ = ui.upgrade_in_event_loop(move |ui| {
                                    ui.set_orb_image(Image::from_rgba8(result));
                                    ui.set_orb_match_info(info.into());
                                });
                            }
                        }

                        ImageJob::Blp(image) => {
                            if let Some(result) = calculate_blp(image) {
                                let _ = ui.upgrade_in_event_loop(move |ui| {
                                    ui.set_blp_image(Image::from_rgba8(result));
                                });
                            }
                        }

                        ImageJob::Histogram(image) => {
                            if let Some(result) = calculate_histogram(image) {
                                let _ = ui.upgrade_in_event_loop(move |ui| {
                                    ui.set_hist_image(Image::from_rgba8(result));
                                });
                            }
                        }

                        ImageJob::KMeans {
                            image,
                            clusters,
                            max_iterations,
                        } => {
                            if let Some(result) = calculate_kmeans(image, clusters, max_iterations)
                            {
                                let _ = ui.upgrade_in_event_loop(move |ui| {
                                    ui.set_kmeans_image(Image::from_rgba8(result));
                                });
                            }
                        }
                    }
                }
            })
            .expect("Failed to start image processing worker");

        Self { sender }
    }

    pub fn calculate_orb(&self, image_a: PixelBuffer, image_b: PixelBuffer) {
        self.send(ImageJob::Orb(image_a, image_b));
    }

    pub fn calculate_blp(&self, image: PixelBuffer) {
        self.send(ImageJob::Blp(image));
    }

    pub fn calculate_histogram(&self, image: PixelBuffer) {
        self.send(ImageJob::Histogram(image));
    }

    pub fn calculate_kmeans(&self, image: PixelBuffer, clusters: usize, max_iterations: usize) {
        self.send(ImageJob::KMeans {
            image,
            clusters,
            max_iterations,
        });
    }

    fn send(&self, job: ImageJob) {
        if self.sender.send(job).is_err() {
            eprintln!("Image worker is no longer running");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn orb_rejects_too_small_images() {
        let small = SharedPixelBuffer::<Rgba8Pixel>::new(16, 16);
        let normal = SharedPixelBuffer::<Rgba8Pixel>::new(64, 64);
        assert!(calculate_orb(small, normal).is_none());
    }

    #[test]
    fn orb_matches_rotated_synthetic_image() {
        let size = 128u32;
        let mut buf_a = SharedPixelBuffer::<Rgba8Pixel>::new(size, size);
        let pixels_a = buf_a.make_mut_slice();

        // Create an asymmetric pattern of sharp squares/corners for ORB detection
        for y in 0..size {
            for x in 0..size {
                let block = ((x / 12) * 7 + (y / 12) * 13) % 5 == 0
                    || ((x + y) % 29 == 0 && x > 20 && x < 108 && y > 20 && y < 108);
                let val = if block && x > 10 && x < 118 && y > 10 && y < 118 {
                    240
                } else {
                    20
                };
                pixels_a[(y * size + x) as usize] = Rgba8Pixel {
                    r: val,
                    g: val,
                    b: val,
                    a: 255,
                };
            }
        }

        // Rotate 90 degrees clockwise: dst(size - 1 - y, x) = src(x, y)
        let mut buf_b = SharedPixelBuffer::<Rgba8Pixel>::new(size, size);
        let pixels_b = buf_b.make_mut_slice();
        let src_a = buf_a.as_slice();
        for y in 0..size {
            for x in 0..size {
                let dst_x = size - 1 - y;
                let dst_y = x;
                pixels_b[(dst_y * size + dst_x) as usize] = src_a[(y * size + x) as usize];
            }
        }

        let (out_buf, summary) = calculate_orb(buf_a, buf_b).expect("ORB comparison should succeed");
        assert_eq!(out_buf.width(), size * 2 + 16);
        assert_eq!(out_buf.height(), size);

        let matches_count: usize = summary
            .split("Matches: ")
            .nth(1)
            .and_then(|s| s.parse().ok())
            .expect("Summary should contain match count");
        assert!(matches_count > 0, "Expected > 0 matches, got: {summary}");
    }
}
