"""
Interactive Hybrid Image Generator
==================================
Creates hybrid images that show different images at different viewing distances.
Based on Oliva et al. "Hybrid Images" (SIGGRAPH 2006)

Features:
- Proper frequency domain filtering (float-based)
- Manual alignment with control points
- Multi-scale preview to test the effect
- Automatic face alignment option (if dlib available)
"""

import cv2
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import os

# Try to import dlib for face alignment
try:
    import dlib
    DLIB_AVAILABLE = True
except ImportError:
    DLIB_AVAILABLE = False
    print("Note: dlib not installed. Face alignment will not be available.")
    print("Install with: pip install dlib")


class HybridImageCore:
    """Core hybrid image algorithms - mathematically correct implementation."""
    
    @staticmethod
    def low_pass_filter(image, sigma):
        """
        Apply Gaussian low-pass filter.
        Returns blurry image (low frequencies only).
        """
        if sigma <= 0:
            return image.astype(np.float64)
        
        # Use float64 to preserve precision
        img_float = image.astype(np.float64)
        
        # ksize=0 lets OpenCV compute optimal kernel size from sigma
        filtered = cv2.GaussianBlur(img_float, (0, 0), sigma)
        return filtered
    
    @staticmethod
    def high_pass_filter(image, sigma):
        """
        Apply high-pass filter (original - low-pass).
        Returns image with only fine details (high frequencies).
        Result can have negative values - this is correct!
        """
        if sigma <= 0:
            return np.zeros_like(image, dtype=np.float64)
        
        img_float = image.astype(np.float64)
        low_freq = cv2.GaussianBlur(img_float, (0, 0), sigma)
        high_freq = img_float - low_freq
        return high_freq
    
    @staticmethod
    def create_hybrid(img_low, img_high, sigma_low, sigma_high, 
                      mode='color', high_boost=1.0, color_source='far',
                      blend_ratio=0.5):
        """
        Create a hybrid image from two source images.
        
        Args:
            img_low: Image visible from far (will be blurred)
            img_high: Image visible up close (will keep details only)
            sigma_low: Blur amount for low-freq image (higher = more blur)
            sigma_high: Cutoff for high-freq image (higher = finer details only)
            mode: 'color' (process RGB), 'luminance' (process L channel only), 
                  'grayscale' (convert to gray first)
            high_boost: Multiplier for high-frequency component (1.0 = normal)
            color_source: 'far', 'close', or 'blend' - which image provides color in luminance mode
            blend_ratio: Ratio for blending (0.0 = only low-freq, 1.0 = only high-freq details)
                        Default 0.5 preserves both. Helps preserve dark areas in close image.
        
        Returns:
            hybrid: The combined hybrid image
            low_component: Low-pass filtered image (for visualization)
            high_component: High-pass filtered image (for visualization)
        """
        # Ensure same size
        if img_low.shape != img_high.shape:
            img_high = cv2.resize(img_high, (img_low.shape[1], img_low.shape[0]),
                                  interpolation=cv2.INTER_LINEAR)
        
        if mode == 'grayscale':
            # Convert both to grayscale
            gray_low = cv2.cvtColor(img_low, cv2.COLOR_BGR2GRAY)
            gray_high = cv2.cvtColor(img_high, cv2.COLOR_BGR2GRAY)
            
            low_component = HybridImageCore.low_pass_filter(gray_low, sigma_low)
            high_component = HybridImageCore.high_pass_filter(gray_high, sigma_high)
            
            # To preserve black areas without creating ugly double-exposure:
            # - Reduce far image's low-freq contribution as blend_ratio increases
            # - Add gray offset that high-freq can subtract from
            # This makes black areas stay dark without mixing both images' base colors
            
            low_scale = 1.0 - (blend_ratio * 0.5)  # 1.0→0.5 as blend goes 0→1
            gray_offset = blend_ratio * 64          # 0→64 as blend goes 0→1
            
            hybrid = low_component * low_scale + high_component * high_boost + gray_offset
            hybrid = np.clip(hybrid, 0, 255).astype(np.uint8)
            hybrid = cv2.cvtColor(hybrid, cv2.COLOR_GRAY2BGR)
            
            low_viz = np.clip(low_component, 0, 255).astype(np.uint8)
            low_viz = cv2.cvtColor(low_viz, cv2.COLOR_GRAY2BGR)
            
            high_viz = np.clip(high_component + 128, 0, 255).astype(np.uint8)
            high_viz = cv2.cvtColor(high_viz, cv2.COLOR_GRAY2BGR)
            
        elif mode == 'luminance':
            # Process only luminance (L channel in LAB space)
            # This preserves color while applying hybrid effect to brightness only
            
            lab_low = cv2.cvtColor(img_low, cv2.COLOR_BGR2LAB).astype(np.float64)
            lab_high = cv2.cvtColor(img_high, cv2.COLOR_BGR2LAB).astype(np.float64)
            
            # Extract L channels
            L_low = lab_low[:, :, 0]
            L_high = lab_high[:, :, 0]
            
            # Apply filters to luminance only
            L_low_filtered = HybridImageCore.low_pass_filter(L_low, sigma_low)
            L_high_filtered = HybridImageCore.high_pass_filter(L_high, sigma_high)
            
            # To preserve black areas without creating ugly double-exposure:
            # - Reduce far image's low-freq contribution as blend_ratio increases
            # - Add gray offset that high-freq can subtract from
            # This makes black areas stay dark without mixing both images' base colors
            
            low_scale = 1.0 - (blend_ratio * 0.5)  # 1.0→0.5 as blend goes 0→1
            gray_offset = blend_ratio * 64          # 0→64 as blend goes 0→1
            
            # Combine luminance with high-frequency details
            L_hybrid = L_low_filtered * low_scale + L_high_filtered * high_boost + gray_offset
            L_hybrid = np.clip(L_hybrid, 0, 255)
            
            # Choose color (a, b channels) source
            if color_source == 'far':
                # Use color from far image (most common)
                a_channel = lab_low[:, :, 1]
                b_channel = lab_low[:, :, 2]
            elif color_source == 'close':
                # Use color from close image
                a_channel = lab_high[:, :, 1]
                b_channel = lab_high[:, :, 2]
            else:  # 'blend'
                # Blend colors from both
                a_channel = (lab_low[:, :, 1] + lab_high[:, :, 1]) / 2
                b_channel = (lab_low[:, :, 2] + lab_high[:, :, 2]) / 2
            
            # Reconstruct LAB image
            lab_hybrid = np.stack([L_hybrid, a_channel, b_channel], axis=2)
            lab_hybrid = np.clip(lab_hybrid, 0, 255).astype(np.uint8)
            
            # Convert back to BGR
            hybrid = cv2.cvtColor(lab_hybrid, cv2.COLOR_LAB2BGR)
            
            # Visualization
            low_viz_L = np.clip(L_low_filtered, 0, 255).astype(np.uint8)
            low_viz = cv2.cvtColor(np.stack([low_viz_L, 
                                              lab_low[:,:,1].astype(np.uint8),
                                              lab_low[:,:,2].astype(np.uint8)], axis=2),
                                   cv2.COLOR_LAB2BGR)
            
            high_viz_L = np.clip(L_high_filtered + 128, 0, 255).astype(np.uint8)
            high_viz = cv2.cvtColor(high_viz_L, cv2.COLOR_GRAY2BGR)
            
        else:  # 'color' mode - original RGB processing
            low_component = HybridImageCore.low_pass_filter(img_low, sigma_low)
            high_component = HybridImageCore.high_pass_filter(img_high, sigma_high)
            
            # To preserve black areas without creating ugly double-exposure:
            # - Reduce far image's low-freq contribution as blend_ratio increases
            # - Add gray offset that high-freq can subtract from
            # This makes black areas stay dark without mixing both images' base colors
            
            low_scale = 1.0 - (blend_ratio * 0.5)  # 1.0→0.5 as blend goes 0→1
            gray_offset = blend_ratio * 64          # 0→64 as blend goes 0→1
            
            # Add high-frequency details on top
            hybrid = low_component * low_scale + high_component * high_boost + gray_offset
            hybrid = np.clip(hybrid, 0, 255).astype(np.uint8)
            
            low_viz = np.clip(low_component, 0, 255).astype(np.uint8)
            high_viz = np.clip(high_component + 128, 0, 255).astype(np.uint8)
        
        return hybrid, low_viz, high_viz
    
    @staticmethod
    def create_multiscale_preview(hybrid, scales=[1.0, 0.5, 0.25, 0.125]):
        """Create preview at multiple scales to simulate viewing distance."""
        previews = []
        h, w = hybrid.shape[:2]
        
        for scale in scales:
            if scale == 1.0:
                previews.append(hybrid.copy())
            else:
                new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
                small = cv2.resize(hybrid, new_size, interpolation=cv2.INTER_AREA)
                # Resize back up to show what it looks like from distance
                back_up = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
                previews.append(back_up)
        
        return previews


class ImageAligner:
    """Image alignment utilities."""
    
    def __init__(self):
        self.face_detector = None
        self.landmark_predictor = None
        
        if DLIB_AVAILABLE:
            try:
                self.face_detector = dlib.get_frontal_face_detector()
                # Check if shape predictor file exists
                predictor_path = "shape_predictor_68_face_landmarks.dat"
                if os.path.exists(predictor_path):
                    self.landmark_predictor = dlib.shape_predictor(predictor_path)
            except Exception as e:
                print(f"dlib initialization error: {e}")
    
    def align_by_resize(self, reference, to_align):
        """Simple alignment by resizing to match dimensions."""
        h, w = reference.shape[:2]
        aligned = cv2.resize(to_align, (w, h), interpolation=cv2.INTER_LINEAR)
        return aligned
    
    def align_by_points(self, reference, to_align, ref_points, align_points):
        """
        Align images using corresponding control points.
        
        Args:
            reference: Reference image
            to_align: Image to transform
            ref_points: List of (x, y) points in reference image
            align_points: List of (x, y) points in to_align image
        
        Returns:
            Aligned image
        """
        if len(ref_points) < 3 or len(align_points) < 3:
            print("Need at least 3 points for alignment")
            return self.align_by_resize(reference, to_align)
        
        ref_pts = np.float32(ref_points)
        align_pts = np.float32(align_points)
        
        h, w = reference.shape[:2]
        
        if len(ref_points) == 3:
            # Affine transform (3 points)
            M = cv2.getAffineTransform(align_pts[:3], ref_pts[:3])
            aligned = cv2.warpAffine(to_align, M, (w, h))
        else:
            # Homography (4+ points)
            M, mask = cv2.findHomography(align_pts, ref_pts, cv2.RANSAC, 5.0)
            if M is not None:
                aligned = cv2.warpPerspective(to_align, M, (w, h))
            else:
                aligned = self.align_by_resize(reference, to_align)
        
        return aligned
    
    def align_faces(self, reference, to_align):
        """
        Align faces using facial landmarks (eyes).
        Requires dlib and shape_predictor_68_face_landmarks.dat
        """
        if not DLIB_AVAILABLE or self.landmark_predictor is None:
            print("Face alignment not available. Using resize.")
            return self.align_by_resize(reference, to_align), False
        
        def get_eye_centers(img):
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = self.face_detector(gray)
            
            if len(faces) == 0:
                return None, None
            
            landmarks = self.landmark_predictor(gray, faces[0])
            
            # Left eye: points 36-41, Right eye: points 42-47
            left_eye = np.mean([(landmarks.part(i).x, landmarks.part(i).y) 
                               for i in range(36, 42)], axis=0)
            right_eye = np.mean([(landmarks.part(i).x, landmarks.part(i).y) 
                                for i in range(42, 48)], axis=0)
            
            return left_eye, right_eye
        
        try:
            ref_left, ref_right = get_eye_centers(reference)
            align_left, align_right = get_eye_centers(to_align)
            
            if ref_left is None or align_left is None:
                return self.align_by_resize(reference, to_align), False
            
            # Calculate transformation based on eye positions
            ref_center = (ref_left + ref_right) / 2
            align_center = (align_left + align_right) / 2
            
            ref_dist = np.linalg.norm(ref_right - ref_left)
            align_dist = np.linalg.norm(align_right - align_left)
            
            scale = ref_dist / align_dist if align_dist > 0 else 1.0
            
            ref_angle = np.arctan2(ref_right[1] - ref_left[1], ref_right[0] - ref_left[0])
            align_angle = np.arctan2(align_right[1] - align_left[1], align_right[0] - align_left[0])
            angle = np.degrees(ref_angle - align_angle)
            
            # Build transformation matrix
            h, w = reference.shape[:2]
            M = cv2.getRotationMatrix2D(tuple(align_center), angle, scale)
            M[0, 2] += ref_center[0] - align_center[0]
            M[1, 2] += ref_center[1] - align_center[1]
            
            aligned = cv2.warpAffine(to_align, M, (w, h))
            return aligned, True
            
        except Exception as e:
            print(f"Face alignment error: {e}")
            return self.align_by_resize(reference, to_align), False


class HybridImageGUI:
    """Main GUI application."""
    
    CANVAS_SIZE = 280
    
    def __init__(self, root):
        self.root = root
        self.root.title("Hybrid Image Generator")
        self.root.geometry("1200x800")
        
        # Core components
        self.core = HybridImageCore()
        self.aligner = ImageAligner()
        
        # Images
        self.img_low = None
        self.img_high = None
        self.img_high_aligned = None
        self.hybrid_result = None
        
        # Control points for manual alignment
        self.points_low = []
        self.points_high = []
        self.selecting_points = False
        self.current_point_target = None
        
        # Parameters
        self.sigma_low = tk.DoubleVar(value=8.0)
        self.sigma_high = tk.DoubleVar(value=4.0)
        self.high_boost = tk.DoubleVar(value=1.0)
        self.blend_ratio = tk.DoubleVar(value=0.5)  # Blend ratio for preserving close image intensity
        self.mode = tk.StringVar(value='luminance')  # Default to luminance mode
        self.color_source = tk.StringVar(value='far')
        
        # Photo references
        self.photo_refs = {}
        
        # Status
        self.status_var = tk.StringVar(value="Load two images to begin")
        
        self._build_ui()
    
    def _build_ui(self):
        """Build the user interface."""
        # Main container
        main = ttk.Frame(self.root, padding="5")
        main.pack(fill=tk.BOTH, expand=True)
        
        # === TOP: Controls ===
        ctrl_frame = ttk.LabelFrame(main, text="Controls", padding="5")
        ctrl_frame.pack(fill=tk.X, pady=(0, 5))
        
        # Row 1: Buttons
        btn_row = ttk.Frame(ctrl_frame)
        btn_row.pack(fill=tk.X, pady=2)
        
        ttk.Button(btn_row, text="Load FAR Image", 
                   command=self._load_low).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_row, text="Load CLOSE Image", 
                   command=self._load_high).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_row, text="Swap", 
                   command=self._swap).pack(side=tk.LEFT, padx=3)
        
        ttk.Separator(btn_row, orient=tk.VERTICAL).pack(side=tk.LEFT, padx=8, fill=tk.Y)
        
        ttk.Button(btn_row, text="Auto-Align (Resize)", 
                   command=self._align_resize).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_row, text="Align Faces", 
                   command=self._align_faces).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_row, text="Manual Align (3 pts)", 
                   command=self._start_manual_align).pack(side=tk.LEFT, padx=3)
        
        ttk.Separator(btn_row, orient=tk.VERTICAL).pack(side=tk.LEFT, padx=8, fill=tk.Y)
        
        ttk.Button(btn_row, text="CREATE HYBRID", 
                   command=self._create_hybrid).pack(side=tk.LEFT, padx=3)
        ttk.Button(btn_row, text="Save", 
                   command=self._save).pack(side=tk.LEFT, padx=3)
        
        # Row 2: Parameters
        param_row = ttk.Frame(ctrl_frame)
        param_row.pack(fill=tk.X, pady=5)
        
        # Sigma Low
        ttk.Label(param_row, text="σ Low (blur):").pack(side=tk.LEFT, padx=(0, 3))
        self.slider_low = tk.Scale(param_row, from_=1, to=30, resolution=0.5,
                                   variable=self.sigma_low, orient=tk.HORIZONTAL, length=120)
        self.slider_low.pack(side=tk.LEFT, padx=(0, 15))
        
        # Sigma High  
        ttk.Label(param_row, text="σ High (detail):").pack(side=tk.LEFT, padx=(0, 3))
        self.slider_high = tk.Scale(param_row, from_=1, to=30, resolution=0.5,
                                    variable=self.sigma_high, orient=tk.HORIZONTAL, length=120)
        self.slider_high.pack(side=tk.LEFT, padx=(0, 15))
        
        # High Boost
        ttk.Label(param_row, text="Detail Boost:").pack(side=tk.LEFT, padx=(0, 3))
        self.slider_boost = tk.Scale(param_row, from_=0.5, to=3.0, resolution=0.1,
                                     variable=self.high_boost, orient=tk.HORIZONTAL, length=100)
        self.slider_boost.pack(side=tk.LEFT, padx=(0, 15))
        
        # Blend Ratio - controls how much of close image's base intensity is preserved
        # Higher values preserve more of the close image's dark/light areas
        ttk.Label(param_row, text="Blend (close):").pack(side=tk.LEFT, padx=(0, 3))
        self.slider_blend = tk.Scale(param_row, from_=0.0, to=1.0, resolution=0.05,
                                     variable=self.blend_ratio, orient=tk.HORIZONTAL, length=100)
        self.slider_blend.pack(side=tk.LEFT, padx=(0, 15))
        
        # Row 3: Mode selection
        mode_row = ttk.Frame(ctrl_frame)
        mode_row.pack(fill=tk.X, pady=5)
        
        # Processing Mode
        mode_frame = ttk.LabelFrame(mode_row, text="Processing Mode", padding="3")
        mode_frame.pack(side=tk.LEFT, padx=5)
        
        ttk.Radiobutton(mode_frame, text="Luminance (recommended)", 
                        variable=self.mode, value='luminance').pack(side=tk.LEFT, padx=3)
        ttk.Radiobutton(mode_frame, text="Full Color", 
                        variable=self.mode, value='color').pack(side=tk.LEFT, padx=3)
        ttk.Radiobutton(mode_frame, text="Grayscale", 
                        variable=self.mode, value='grayscale').pack(side=tk.LEFT, padx=3)
        
        # Color Source (for luminance mode)
        color_frame = ttk.LabelFrame(mode_row, text="Color From (luminance mode)", padding="3")
        color_frame.pack(side=tk.LEFT, padx=15)
        
        ttk.Radiobutton(color_frame, text="Far Image", 
                        variable=self.color_source, value='far').pack(side=tk.LEFT, padx=3)
        ttk.Radiobutton(color_frame, text="Close Image", 
                        variable=self.color_source, value='close').pack(side=tk.LEFT, padx=3)
        ttk.Radiobutton(color_frame, text="Blend Both", 
                        variable=self.color_source, value='blend').pack(side=tk.LEFT, padx=3)
        
        # Status
        ttk.Label(ctrl_frame, textvariable=self.status_var, 
                  font=('Arial', 9, 'italic')).pack(anchor=tk.W)
        
        # === MIDDLE: Source Images ===
        source_frame = ttk.Frame(main)
        source_frame.pack(fill=tk.X, pady=5)
        
        # FAR image (low freq)
        low_frame = ttk.LabelFrame(source_frame, text="FAR Image (Low Frequency)")
        low_frame.pack(side=tk.LEFT, padx=5)
        self.canvas_low = tk.Canvas(low_frame, width=self.CANVAS_SIZE, 
                                    height=self.CANVAS_SIZE, bg='#e8e8e8')
        self.canvas_low.pack(padx=3, pady=3)
        self.canvas_low.bind("<Button-1>", lambda e: self._on_canvas_click(e, 'low'))
        
        # CLOSE image (high freq)
        high_frame = ttk.LabelFrame(source_frame, text="CLOSE Image (High Frequency)")
        high_frame.pack(side=tk.LEFT, padx=5)
        self.canvas_high = tk.Canvas(high_frame, width=self.CANVAS_SIZE, 
                                     height=self.CANVAS_SIZE, bg='#e8e8e8')
        self.canvas_high.pack(padx=3, pady=3)
        self.canvas_high.bind("<Button-1>", lambda e: self._on_canvas_click(e, 'high'))
        
        # Aligned image
        aligned_frame = ttk.LabelFrame(source_frame, text="Aligned CLOSE Image")
        aligned_frame.pack(side=tk.LEFT, padx=5)
        self.canvas_aligned = tk.Canvas(aligned_frame, width=self.CANVAS_SIZE, 
                                        height=self.CANVAS_SIZE, bg='#e8e8e8')
        self.canvas_aligned.pack(padx=3, pady=3)
        
        # === BOTTOM: Results ===
        result_frame = ttk.Frame(main)
        result_frame.pack(fill=tk.X, pady=5)
        
        # Low-pass
        lp_frame = ttk.LabelFrame(result_frame, text="Low-Pass (blurred)")
        lp_frame.pack(side=tk.LEFT, padx=5)
        self.canvas_lp = tk.Canvas(lp_frame, width=self.CANVAS_SIZE, 
                                   height=self.CANVAS_SIZE, bg='#e8e8e8')
        self.canvas_lp.pack(padx=3, pady=3)
        
        # High-pass
        hp_frame = ttk.LabelFrame(result_frame, text="High-Pass (details)")
        hp_frame.pack(side=tk.LEFT, padx=5)
        self.canvas_hp = tk.Canvas(hp_frame, width=self.CANVAS_SIZE, 
                                   height=self.CANVAS_SIZE, bg='#e8e8e8')
        self.canvas_hp.pack(padx=3, pady=3)
        
        # HYBRID
        hybrid_frame = ttk.LabelFrame(result_frame, text="★ HYBRID RESULT ★")
        hybrid_frame.pack(side=tk.LEFT, padx=5)
        self.canvas_hybrid = tk.Canvas(hybrid_frame, width=self.CANVAS_SIZE, 
                                       height=self.CANVAS_SIZE, bg='#d0d0d0')
        self.canvas_hybrid.pack(padx=3, pady=3)
        
        # Distance preview (simulated viewing distance)
        preview_frame = ttk.LabelFrame(result_frame, text="Simulated Distance")
        preview_frame.pack(side=tk.LEFT, padx=5)
        self.canvas_preview = tk.Canvas(preview_frame, width=self.CANVAS_SIZE, 
                                        height=self.CANVAS_SIZE, bg='#e8e8e8')
        self.canvas_preview.pack(padx=3, pady=3)
        
        # Distance slider
        self.distance_var = tk.DoubleVar(value=1.0)
        dist_slider = tk.Scale(preview_frame, from_=1.0, to=8.0, resolution=0.5,
                               variable=self.distance_var, orient=tk.HORIZONTAL,
                               label="Zoom out", length=150, command=self._update_preview)
        dist_slider.pack(pady=2)
    
    def _show_image(self, img, canvas, key):
        """Display image on canvas."""
        if img is None:
            return
        
        try:
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w = img_rgb.shape[:2]
            
            scale = min(self.CANVAS_SIZE / w, self.CANVAS_SIZE / h)
            new_w, new_h = int(w * scale), int(h * scale)
            
            if new_w > 0 and new_h > 0:
                resized = cv2.resize(img_rgb, (new_w, new_h))
                pil_img = Image.fromarray(resized)
                photo = ImageTk.PhotoImage(pil_img)
                
                self.photo_refs[key] = photo
                
                canvas.delete("all")
                x = (self.CANVAS_SIZE - new_w) // 2
                y = (self.CANVAS_SIZE - new_h) // 2
                canvas.create_image(x, y, anchor=tk.NW, image=photo)
                
                # Store scale info for point picking
                if key in ['low', 'high']:
                    canvas.scale_factor = scale
                    canvas.offset_x = x
                    canvas.offset_y = y
                    
        except Exception as e:
            print(f"Display error: {e}")
    
    def _load_low(self):
        """Load the far/low-frequency image."""
        path = filedialog.askopenfilename(
            title="Select FAR Image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tiff"), ("All", "*.*")]
        )
        if path:
            img = cv2.imread(path)
            if img is not None:
                self.img_low = img
                self.points_low = []
                self._show_image(img, self.canvas_low, 'low')
                self.status_var.set(f"Loaded FAR: {os.path.basename(path)}")
                
                if self.img_high is not None:
                    self._align_resize()
            else:
                messagebox.showerror("Error", "Could not load image")
    
    def _load_high(self):
        """Load the close/high-frequency image."""
        path = filedialog.askopenfilename(
            title="Select CLOSE Image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tiff"), ("All", "*.*")]
        )
        if path:
            img = cv2.imread(path)
            if img is not None:
                self.img_high = img
                self.points_high = []
                self._show_image(img, self.canvas_high, 'high')
                self.status_var.set(f"Loaded CLOSE: {os.path.basename(path)}")
                
                if self.img_low is not None:
                    self._align_resize()
            else:
                messagebox.showerror("Error", "Could not load image")
    
    def _swap(self):
        """Swap the two images."""
        self.img_low, self.img_high = self.img_high, self.img_low
        self.points_low, self.points_high = self.points_high, self.points_low
        
        if self.img_low is not None:
            self._show_image(self.img_low, self.canvas_low, 'low')
        if self.img_high is not None:
            self._show_image(self.img_high, self.canvas_high, 'high')
        
        if self.img_low is not None and self.img_high is not None:
            self._align_resize()
        
        self.status_var.set("Images swapped")
    
    def _align_resize(self):
        """Simple alignment by resizing."""
        if self.img_low is None or self.img_high is None:
            return
        
        self.img_high_aligned = self.aligner.align_by_resize(self.img_low, self.img_high)
        self._show_image(self.img_high_aligned, self.canvas_aligned, 'aligned')
        self.status_var.set("Aligned by resize. Ready to create hybrid!")
    
    def _align_faces(self):
        """Align using facial landmarks."""
        if self.img_low is None or self.img_high is None:
            messagebox.showwarning("Warning", "Load both images first!")
            return
        
        self.status_var.set("Aligning faces...")
        self.root.update()
        
        self.img_high_aligned, success = self.aligner.align_faces(self.img_low, self.img_high)
        self._show_image(self.img_high_aligned, self.canvas_aligned, 'aligned')
        
        if success:
            self.status_var.set("Face alignment successful!")
        else:
            self.status_var.set("Face detection failed. Using resize alignment.")
    
    def _start_manual_align(self):
        """Start manual point selection for alignment."""
        if self.img_low is None or self.img_high is None:
            messagebox.showwarning("Warning", "Load both images first!")
            return
        
        self.points_low = []
        self.points_high = []
        self.selecting_points = True
        self.current_point_target = 'low'
        
        self._show_image(self.img_low, self.canvas_low, 'low')
        self._show_image(self.img_high, self.canvas_high, 'high')
        
        self.status_var.set("Click 3 matching points on FAR image (e.g., eyes + nose)")
        messagebox.showinfo("Manual Alignment", 
                           "Click 3 matching points on each image:\n"
                           "1. First, click 3 points on the FAR image\n"
                           "2. Then, click the SAME 3 points on the CLOSE image\n\n"
                           "Tip: Use eyes and nose/mouth for faces")
    
    def _on_canvas_click(self, event, canvas_name):
        """Handle clicks for manual point selection."""
        if not self.selecting_points:
            return
        
        canvas = self.canvas_low if canvas_name == 'low' else self.canvas_high
        
        # Check if this is the correct canvas to click
        if canvas_name != self.current_point_target:
            return
        
        # Convert canvas coords to image coords
        scale = getattr(canvas, 'scale_factor', 1.0)
        offset_x = getattr(canvas, 'offset_x', 0)
        offset_y = getattr(canvas, 'offset_y', 0)
        
        img_x = (event.x - offset_x) / scale
        img_y = (event.y - offset_y) / scale
        
        # Store point
        if canvas_name == 'low':
            self.points_low.append((img_x, img_y))
            # Draw marker
            canvas.create_oval(event.x-5, event.y-5, event.x+5, event.y+5, 
                              fill='red', outline='white', width=2)
            canvas.create_text(event.x+10, event.y, text=str(len(self.points_low)),
                              fill='red', font=('Arial', 12, 'bold'))
            
            if len(self.points_low) >= 3:
                self.current_point_target = 'high'
                self.status_var.set("Now click the SAME 3 points on CLOSE image")
        else:
            self.points_high.append((img_x, img_y))
            canvas.create_oval(event.x-5, event.y-5, event.x+5, event.y+5,
                              fill='blue', outline='white', width=2)
            canvas.create_text(event.x+10, event.y, text=str(len(self.points_high)),
                              fill='blue', font=('Arial', 12, 'bold'))
            
            if len(self.points_high) >= 3:
                self.selecting_points = False
                self._apply_manual_alignment()
    
    def _apply_manual_alignment(self):
        """Apply alignment using the selected points."""
        if len(self.points_low) < 3 or len(self.points_high) < 3:
            self.status_var.set("Not enough points. Need 3 points on each image.")
            return
        
        self.img_high_aligned = self.aligner.align_by_points(
            self.img_low, self.img_high, 
            self.points_low[:3], self.points_high[:3]
        )
        self._show_image(self.img_high_aligned, self.canvas_aligned, 'aligned')
        self.status_var.set("Manual alignment complete! Ready to create hybrid.")
    
    def _create_hybrid(self):
        """Create the hybrid image."""
        if self.img_low is None or self.img_high is None:
            messagebox.showwarning("Warning", "Load both images first!")
            return
        
        # Use aligned image if available
        img_high = self.img_high_aligned if self.img_high_aligned is not None else self.img_high
        
        # Ensure same size
        if self.img_low.shape != img_high.shape:
            img_high = cv2.resize(img_high, (self.img_low.shape[1], self.img_low.shape[0]))
        
        self.status_var.set("Creating hybrid...")
        self.root.update()
        
        # Create hybrid with selected mode
        sigma_l = self.sigma_low.get()
        sigma_h = self.sigma_high.get()
        boost = self.high_boost.get()
        blend = self.blend_ratio.get()
        mode = self.mode.get()
        color_src = self.color_source.get()
        
        hybrid, low_viz, high_viz = self.core.create_hybrid(
            self.img_low, img_high, sigma_l, sigma_h,
            mode=mode, high_boost=boost, color_source=color_src,
            blend_ratio=blend
        )
        
        self.hybrid_result = hybrid
        
        # Show results
        self._show_image(low_viz, self.canvas_lp, 'lowpass')
        self._show_image(high_viz, self.canvas_hp, 'highpass')
        self._show_image(hybrid, self.canvas_hybrid, 'hybrid')
        
        # Update distance preview
        self._update_preview()
        
        self.status_var.set(f"Hybrid created! Mode={mode}, σ_low={sigma_l}, σ_high={sigma_h}, boost={boost}, blend={blend}")
    
    def _update_preview(self, event=None):
        """Update the distance preview."""
        if self.hybrid_result is None:
            return
        
        scale = 1.0 / self.distance_var.get()
        h, w = self.hybrid_result.shape[:2]
        
        # Downsample then upsample to simulate viewing from distance
        small_size = (max(1, int(w * scale)), max(1, int(h * scale)))
        small = cv2.resize(self.hybrid_result, small_size, interpolation=cv2.INTER_AREA)
        back = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        
        self._show_image(back, self.canvas_preview, 'preview')
    
    def _save(self):
        """Save the hybrid result."""
        if self.hybrid_result is None:
            messagebox.showwarning("Warning", "Create a hybrid image first!")
            return
        
        path = filedialog.asksaveasfilename(
            title="Save Hybrid Image",
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("All", "*.*")]
        )
        
        if path:
            cv2.imwrite(path, self.hybrid_result)
            self.status_var.set(f"Saved: {os.path.basename(path)}")
            messagebox.showinfo("Saved", f"Image saved to:\n{path}")


def main():
    root = tk.Tk()
    app = HybridImageGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
