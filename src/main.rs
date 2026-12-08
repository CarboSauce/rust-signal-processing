use std::error::Error;

use crate::{LoadingError::ErrorOpening, img_worker::ImgWorker};

slint::include_modules!();

mod img_worker;

enum LoadingError {
    Canceled,
    ErrorOpening(String),
}

fn open_file() -> Result<slint::Image, LoadingError> {
    let dialog = rfd::FileDialog::new()
        .set_title("Select image file")
        .add_filter("Image", &["png", "bmp", "jpg", "jpeg", "avif", "svg"]);

    let Some(file) = dialog.pick_file() else {
        return Err(LoadingError::Canceled);
    };

    slint::Image::load_from_path(&file).map_err(|e| ErrorOpening(e.to_string()))
}

#[derive(Debug)]
enum ImageSaveError {
    Canceled,
    Conversion(String),
    Saving(String),
}

fn save_image(img: slint::Image) -> Result<(), ImageSaveError> {
    let Some(file) = rfd::FileDialog::new()
        .set_title("Save image")
        .add_filter("PNG image", &["png"])
        .add_filter("JPEG image", &["jpg", "jpeg"])
        .add_filter("Bitmap image", &["bmp"])
        .set_file_name("image.png")
        .save_file()
    else {
        return Err(ImageSaveError::Canceled);
    };

    let rgba = img
        .to_rgba8()
        .ok_or_else(|| ImageSaveError::Conversion("Could not convert image to RGBA".into()))?;

    let width = rgba.width();
    let height = rgba.height();

    let buffer: Vec<u8> = rgba
        .as_slice()
        .iter()
        .flat_map(|pixel| [pixel.r, pixel.g, pixel.b, pixel.a])
        .collect();

    let format = match file
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or("")
        .to_lowercase()
        .as_str()
    {
        "png" => image::ImageFormat::Png,
        "jpg" | "jpeg" => image::ImageFormat::Jpeg,
        "bmp" => image::ImageFormat::Bmp,
        _ => {
            return Err(ImageSaveError::Saving("Unsupported image format".into()));
        }
    };

    let image = image::RgbaImage::from_raw(width, height, buffer)
        .ok_or_else(|| ImageSaveError::Conversion("Invalid image buffer".into()))?;

    image
        .save_with_format(&file, format)
        .map_err(|e| ImageSaveError::Saving(e.to_string()))?;

    Ok(())
}
fn calc_average(data: &[u8]) -> f32 {
    data.iter().fold(0.0f32, |c, &x| c + x as f32) / data.len() as f32
}

fn calc_median(data: &mut [u8]) -> u8 {
    *data.select_nth_unstable(data.len() / 2).1
}

fn calc_variance(data: &[u8], average: f32) -> f32 {
    data.iter().fold(0.0f32, |c, &x| {
        c + (x as f32 - average) * (x as f32 - average)
    }) / data.len() as f32
}

fn calc_std_deviation(variance: f32) -> f32 {
    variance.sqrt()
}
fn extract_rect_channels(
    pixels: &[slint::Rgba8Pixel],
    image_width: i32,
    image_height: i32,
    area: Area,
) -> Vec<Vec<u8>> {
    assert!(area.x < image_width);
    assert!(area.y < image_height);
    assert!(area.x + area.width <= image_width);
    assert!(area.y + area.height <= image_height);

    let mut result: Vec<Vec<u8>> = (0..3)
        .map(|_| Vec::with_capacity(area.width as usize * area.height as usize))
        .collect::<Vec<_>>();

    for row in area.y..area.y + area.height {
        let row_start = row * image_width + area.x;

        for col in 0..area.width {
            let pixel_start = row_start + col;
            let pixel_start = pixel_start as usize;

            result[0].push(pixels[pixel_start].r);
            result[1].push(pixels[pixel_start].g);
            result[2].push(pixels[pixel_start].b);
        }
    }

    result
}

fn calculate_image(area: Area, img: slint::Image) -> Option<ImageCalculatedData> {
    if (area.x == 0) || (area.y == 0) || (area.x + area.width == 0) || (area.y + area.height == 0) {
        return None;
    }

    let mut data = img.to_rgba8()?;

    let data = data.make_mut_slice();
    let mut data = extract_rect_channels(
        data,
        img.size().width as i32,
        img.size().height as i32,
        area,
    );

    if data[0].is_empty() || data[1].is_empty() || data[2].is_empty() {
        return None;
    }

    let avg_r = calc_average(data[0].as_slice());
    let avg_g = calc_average(data[1].as_slice());
    let avg_b = calc_average(data[2].as_slice());

    let median_r = calc_median(data[0].as_mut_slice());
    let median_g = calc_median(data[1].as_mut_slice());
    let median_b = calc_median(data[2].as_mut_slice());

    let variance_r = calc_variance(data[0].as_mut_slice(), avg_r);
    let variance_g = calc_variance(data[1].as_mut_slice(), avg_g);
    let variance_b = calc_variance(data[2].as_mut_slice(), avg_b);

    let std_dev_r = calc_std_deviation(variance_r);
    let std_dev_g = calc_std_deviation(variance_g);
    let std_dev_b = calc_std_deviation(variance_b);

    Some(ImageCalculatedData {
        red_data: ImageChannelCalculatedData {
            average: avg_r,
            median: median_r as f32,
            variance: variance_r,
            std_deviation: std_dev_r,
        },
        green_data: ImageChannelCalculatedData {
            average: avg_g,
            median: median_g as f32,
            variance: variance_g,
            std_deviation: std_dev_g,
        },
        blue_data: ImageChannelCalculatedData {
            average: avg_b,
            median: median_b as f32,
            variance: variance_b,
            std_deviation: std_dev_b,
        },
    })
}

use serde::Serialize;

#[derive(Serialize)]
struct HistogramData {
    format_version: u32,
    source: String,
    width: u32,
    height: u32,
    pixel_count: u64,
    histogram: ColorHistograms,
}

#[derive(Serialize)]
struct ColorHistograms {
    red: Vec<u64>,
    green: Vec<u64>,
    blue: Vec<u64>,
}

use std::fs::File;
use std::io::BufWriter;
use std::path::PathBuf;

fn run_histograms(paths: Vec<PathBuf>) -> Result<(), Box<dyn Error>> {
    if paths.len() < 2 {
        return Err("Provide at least one input image and an output directory".into());
    }

    let mut paths = paths;
    let output_dir = paths.pop().unwrap();

    std::fs::create_dir_all(&output_dir)?;

    for input_path in paths {
        println!("Processing: {}", input_path.display());

        let image = image::open(&input_path)?.to_rgba8();
        let (width, height) = image.dimensions();

        let mut red = vec![0u64; 256];
        let mut green = vec![0u64; 256];
        let mut blue = vec![0u64; 256];

        // Calculate RGB histograms.
        for pixel in image.pixels() {
            red[pixel[0] as usize] += 1;
            green[pixel[1] as usize] += 1;
            blue[pixel[2] as usize] += 1;
        }

        let data = HistogramData {
            format_version: 1,
            source: input_path
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .to_string(),
            width,
            height,
            pixel_count: width as u64 * height as u64,
            histogram: ColorHistograms { red, green, blue },
        };

        let name = input_path.file_stem().unwrap_or_default().to_string_lossy();

        let output_path = output_dir.join(format!("{}_hist.json", name));

        let file = File::create(&output_path)?;
        let writer = BufWriter::new(file);

        serde_json::to_writer_pretty(writer, &data)?;

        println!("Saved: {}", output_path.display());
    }

    println!("All histograms generated!");

    Ok(())
}
use clap::Parser;

#[derive(Parser, Debug)]
#[command(name = "image-processor")]
#[command(about = "Image processing application")]
struct Args {
    /// Calculate histograms for all supplied images
    #[arg(long)]
    hist: bool,

    /// Input image files followed by the output directory
    #[arg(value_name = "PATH", num_args = 0..)]
    paths: Vec<PathBuf>,
}

fn open_file_with_dialogs(on_loaded: impl FnOnce(slint::Image)) {
    match open_file() {
        Ok(val) => on_loaded(val),
        Err(ErrorOpening(err)) => {
            let dialog = ErrorDialog::new().unwrap();
            dialog.set_error_text(err.into());
            dialog.show().unwrap();
        }
        Err(LoadingError::Canceled) => {
            let dialog = CanceledDialog::new().unwrap();
            dialog.show().unwrap();
        }
    }
}

fn run_gui() -> Result<(), Box<dyn Error>> {
    let ui = AppWindow::new()?;
    let ui_handle = ui.as_weak();
    ui.on_file_open(move || {
        let ui_handle = ui_handle.clone();
        open_file_with_dialogs(move |val| {
            ui_handle.unwrap().set_original_image(val);
        });
    });

    let ui_handle_a = ui.as_weak();
    ui.on_load_orb_image_a(move || {
        let ui_handle = ui_handle_a.clone();
        open_file_with_dialogs(move |val| {
            ui_handle.unwrap().set_orb_image_a(val);
        });
    });

    let ui_handle_b = ui.as_weak();
    ui.on_load_orb_image_b(move || {
        let ui_handle = ui_handle_b.clone();
        open_file_with_dialogs(move |val| {
            ui_handle.unwrap().set_orb_image_b(val);
        });
    });

    let ui_handle = ui.as_weak();
    ui.on_calculate_data(move |rec| {
        let ui = ui_handle.unwrap();
        let img = ui.get_original_image();
        let Some(data) = calculate_image(rec, img) else {
            return;
        };
        let dialog = ImageDataDialog::new().unwrap();
        dialog.set_image_data(data);
        dialog.show().unwrap();
    });

    let worker = img_worker::ImgWorker::new(ui.as_weak());

    let blp_worker = worker.clone();
    ui.on_calculate_blp(move |img| {
        if let Some(buffer) = img.to_rgba8() {
            blp_worker.calculate_blp(buffer);
        }
    });

    let histogram_worker = worker.clone();
    ui.on_calculate_histogram(move |img| {
        if let Some(buffer) = img.to_rgba8() {
            histogram_worker.calculate_histogram(buffer);
        }
    });

    let kmeans_worker = worker.clone();
    ui.on_calculate_kmeans(move |img, clusters, max_iterations| {
        if let Some(buffer) = img.to_rgba8() {
            kmeans_worker.calculate_kmeans(buffer, clusters as usize, max_iterations as usize);
        }
    });

    let orb_worker = worker.clone();
    ui.on_calculate_orb(move |img_a, img_b| {
        if let (Some(buf_a), Some(buf_b)) = (img_a.to_rgba8(), img_b.to_rgba8()) {
            orb_worker.calculate_orb(buf_a, buf_b);
        }
    });

    ui.on_save_histogram(move |img| match save_image(img) {
        Err(ImageSaveError::Conversion(err)) => {
            let dialog = ErrorDialog::new().unwrap();
            dialog.set_error_text(err.into());
            dialog.show().unwrap();
        }
        Err(ImageSaveError::Saving(err)) => {
            let dialog = ErrorDialog::new().unwrap();
            dialog.set_error_text(err.into());
            dialog.show().unwrap();
        }
        Err(ImageSaveError::Canceled) => {
            let dialog = CanceledDialog::new().unwrap();
            dialog.show().unwrap();
        }
        _ => {}
    });

    ui.run()?;

    Ok(())
}
fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();

    if args.hist {
        run_histograms(args.paths)?;
    } else {
        run_gui()?;
    }

    Ok(())
}
