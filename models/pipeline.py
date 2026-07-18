import logging
from PIL import Image, ImageFilter, ImageEnhance

logger = logging.getLogger(__name__)

def loose_crop(img: Image.Image, face_box: dict) -> tuple:
    """
    Step 2: Auto Crop & Center (Loose Crop)
    Crops a loose box centered around the face and including the neck and shoulders.
    This reduces the size of the image for background removal and upscaling,
    making the process faster and less memory-intensive.

    Returns:
        (cropped_img, adjusted_face_box)
    """
    try:
        w, h = img.size
        fx, fy, fw, fh = float(face_box["x"]), float(face_box["y"]), float(face_box["w"]), float(face_box["h"])

        # Calculate loose crop boundaries relative to face dimensions
        # We extend the box: 0.8 * fw on left/right, 0.9 * fh on top, and 2.5 * fh on bottom
        x1 = int(fx - fw * 0.8)
        y1 = int(fy - fh * 0.9)
        x2 = int(fx + fw * 1.8)
        y2 = int(fy + fh * 2.5)

        # Pad if the crop box falls outside original image boundaries
        pad_left = max(0, -x1)
        pad_top = max(0, -y1)
        pad_right = max(0, x2 - w)
        pad_bottom = max(0, y2 - h)

        # Coordinates clamped to image boundaries
        src_x1 = max(0, x1)
        src_y1 = max(0, y1)
        src_x2 = min(w, x2)
        src_y2 = min(h, y2)

        # Crop the valid region
        crop_area = img.crop((src_x1, src_y1, src_x2, src_y2))

        # Create a new padded canvas (using pure white background default)
        target_w = (src_x2 - src_x1) + pad_left + pad_right
        target_h = (src_y2 - src_y1) + pad_top + pad_bottom
        padded_img = Image.new("RGB", (target_w, target_h), (255, 255, 255))
        padded_img.paste(crop_area, (pad_left, pad_top))

        # Adjust face box coordinates relative to the new cropped image
        adjusted_face_box = {
            "x": int(fx - x1),
            "y": int(fy - y1),
            "w": int(fw),
            "h": int(fh)
        }
        return padded_img, adjusted_face_box
    except Exception as e:
        logger.error(f"Error in loose_crop: {e}", exc_info=True)
        # Return fallback original image and coordinates
        return img, face_box


def run_passport_pipeline(
    pil_image: Image.Image,
    country_code: str,
    remove_bg: bool = True,
    bg_color_hex: str = "#FFFFFF",
    enable_hd: bool = False,
    white_balance: bool = False,
    denoise: bool = False,
    auto_clahe: bool = False,
    brightness: float = 1.0,
    contrast: float = 1.0,
    sharpness: float = 1.0,
    saturation: float = 1.0,
    scale: float = 1.0,
    x_offset: int = 0,
    y_offset: int = 0,
    manual_rotation: float = 0.0,
    face_box_override: dict = None,
    gamma: float = 1.0,
    metadata: dict = None
) -> Image.Image:
    """
    Executes the 10-step structured pipeline sequentially with Smart Processing:
    1. Face Detection & Leveling
    2. Auto Crop & Center (Loose Crop)
    3. rembg (Background Removal - skipped if already compliant)
    4. Edge Refinement (Hair Mask Cleanup)
    5. OpenCV Enhancement / White Balance / CLAHE (skipped if already optimal)
    6. CodeFormer / Real-ESRGAN (or PIL HD upscaler)
    7. Unsharp Mask (OpenCV-based Adaptive Sharpening - skipped if already sharp)
    8. Passport Size Crop & Resize (Final scale & 300 DPI)
    """
    import numpy as np
    from models.face_detector import align_and_detect
    from models.bg_removal import remove_background, is_background_compliant
    from models.enhancement import enhance_image, apply_opencv_sharpening, CV2_AVAILABLE
    from models.super_resolution import enhance_hd
    from models.crop_engine import crop_and_resize
    from models.auto_enhance import auto_enhance

    applied_corrections = []
    warnings = []

    # ── Step 0: Pre-analysis for Smart Processing Engine ───────────
    try:
        analysis_res = auto_enhance(pil_image)
        analysis = analysis_res.get("analysis", {})
        
        # Smart Sharpening Decision
        should_sharpen = (sharpness != 1.0)
        if sharpness == 1.0:
            if analysis.get("is_blurry", False):
                should_sharpen = True
                sharpness = 1.3
                applied_corrections.append("Applied adaptive unsharp mask sharpening (image was blurry)")
                logger.info("Smart Engine: Blurry image detected. Auto-enabled sharpening.")
            else:
                logger.info("Smart Engine: Image is sharp. Skipping sharpening.")
        else:
            applied_corrections.append("Applied manual sharpness adjustment")

        # Smart Brightness/Contrast Decision
        adjust_colors = False
        if brightness != 1.0 or contrast != 1.0 or saturation != 1.0 or gamma != 1.0 or denoise or white_balance or auto_clahe:
            adjust_colors = True
            
        # If user left settings at default, check if we actually need correction
        if not adjust_colors:
            if analysis.get("is_dark", False):
                adjust_colors = True
                brightness = 1.15
                applied_corrections.append("Auto-corrected brightness (under-exposed)")
                logger.info("Smart Engine: Dark image detected. Auto-adjusted brightness.")
            elif analysis.get("is_overexposed", False):
                adjust_colors = True
                brightness = 0.85
                applied_corrections.append("Auto-corrected brightness (over-exposed)")
                logger.info("Smart Engine: Overexposed image detected. Auto-reduced brightness.")
            
            if analysis.get("is_low_contrast", False):
                adjust_colors = True
                contrast = 1.15
                applied_corrections.append("Auto-corrected contrast (low contrast)")
                logger.info("Smart Engine: Low contrast image detected. Auto-adjusted contrast.")
    except Exception as ae_err:
        logger.warning(f"Smart pre-analysis failed: {ae_err}")
        should_sharpen = (sharpness != 1.0)
        adjust_colors = True

    # ── Step 1: Face Detection & Leveling ──────────────────────────
    aligned_img, face_box, eyes, auto_angle = align_and_detect(pil_image)
    if face_box_override:
        face_box = face_box_override

    if abs(auto_angle) >= 0.5:
        applied_corrections.append(f"Auto-rotated image by {auto_angle:.1f}° to level horizon")
    else:
        logger.info("Smart Engine: Horizontal tilt is minimal. Skipping auto-rotation.")

    # Check 3D pose warnings
    pose = face_box.get("pose", {}) if face_box else {}
    yaw = pose.get("yaw", 0.0)
    pitch = pose.get("pitch", 0.0)
    if abs(yaw) > 8.0:
        warnings.append(f"Head turned too far horizontally (Yaw: {yaw:.1f}°)")
    if abs(pitch) > 8.0:
        warnings.append(f"Head tilted too far vertically (Pitch: {pitch:.1f}°)")
    if abs(auto_angle + manual_rotation) > 5.0:
        warnings.append(f"Excessive head tilt (Roll: {auto_angle + manual_rotation:.1f}°)")

    # ── Step 2: Auto Crop & Center (Loose Crop) ────────────────────
    cropped_loose, adjusted_face_box = loose_crop(aligned_img, face_box)
    img_work = cropped_loose

    # ── Step 3: rembg Background Removal (Smart Bypass) ────────────
    if remove_bg:
        try:
            if is_background_compliant(img_work, bg_color_hex):
                logger.info("Smart Engine: Background is already uniform & compliant. Skipping background removal.")
                # We still convert the image to clean RGB/RGBA mode
                if bg_color_hex.strip().lower() == "transparent":
                    img_work = img_work.convert("RGBA")
                else:
                    img_work = img_work.convert("RGB")
            else:
                logger.info("Smart Engine: Background is not compliant. Running model segmentation.")
                img_work = remove_background(img_work, bg_color_hex)
                applied_corrections.append(f"Replaced background with solid color ({bg_color_hex})")
        except Exception as bg_err:
            logger.warning(f"Background check/removal failed: {bg_err}")
            img_work = remove_background(img_work, bg_color_hex)
            applied_corrections.append("Replaced background with solid color")

    # ── Step 5, 6, 7: OpenCV Enhancement, White Balance, CLAHE ────
    if adjust_colors:
        img_work = enhance_image(
            img_work,
            brightness=brightness,
            contrast=contrast,
            sharpness=1.0,  # Sharpen at Step 9
            saturation=saturation,
            denoise=denoise,
            white_balance=white_balance,
            auto_clahe=auto_clahe,
            gamma=gamma
        )
        if white_balance:
            applied_corrections.append("Applied color-balance (White Balance)")
        if auto_clahe:
            applied_corrections.append("Applied adaptive CLAHE local contrast boost")
        if denoise:
            applied_corrections.append("Applied skin-preserving noise reduction")
        if brightness != 1.0 or contrast != 1.0:
            applied_corrections.append("Applied manual exposure/contrast adjustments")
    else:
        logger.info("Smart Engine: Colors and exposure already optimal. Skipping enhancements.")

    # ── Step 8: CodeFormer / Real-ESRGAN / HD Enhancement ──────────
    orig_w, orig_h = img_work.size
    img_work = enhance_hd(img_work, enable_ai=enable_hd)
    new_w, new_h = img_work.size
    
    if new_w != orig_w or new_h != orig_h:
        scale_x = new_w / orig_w
        scale_y = new_h / orig_h
        adjusted_face_box = {
            "x": int(adjusted_face_box["x"] * scale_x),
            "y": int(adjusted_face_box["y"] * scale_y),
            "w": int(adjusted_face_box["w"] * scale_x),
            "h": int(adjusted_face_box["h"] * scale_y)
        }
        if enable_hd:
            applied_corrections.append("Applied AI CodeFormer face restoration and upscaling")
        else:
            applied_corrections.append("Applied multi-pass computational HD upscaling")

    # ── Step 9: Unsharp Mask (OpenCV-based Adaptive) ───────────────
    if should_sharpen:
        try:
            if CV2_AVAILABLE:
                img_np = np.array(img_work.convert("RGB"))
                sharpened_np = apply_opencv_sharpening(img_np, amount=sharpness)
                img_work = Image.fromarray(sharpened_np)
                if "Applied adaptive unsharp mask sharpening" not in "".join(applied_corrections):
                    applied_corrections.append("Applied OpenCV unsharp mask sharpening")
            else:
                # Pillow fallback
                from PIL import ImageEnhance, ImageFilter
                enhancer = ImageEnhance.Sharpness(img_work)
                img_work = enhancer.enhance(sharpness)
                img_work = img_work.filter(ImageFilter.UnsharpMask(radius=1.0, percent=120, threshold=2))
                applied_corrections.append("Applied fallback Pillow unsharp mask sharpening")
        except Exception as e:
            logger.warning(f"OpenCV Sharpening failed: {e}")

    # ── Step 10: Passport Size Crop & Resize ───────────────────────
    final_passport = crop_and_resize(
        img_work,
        adjusted_face_box,
        country_code,
        scale=scale,
        x_offset=x_offset,
        y_offset=y_offset,
        manual_rotation=manual_rotation
    )

    # Populate metadata dictionary if provided
    if isinstance(metadata, dict):
        metadata["applied_corrections"] = applied_corrections
        metadata["warnings"] = warnings

    return final_passport
