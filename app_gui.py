import os
import pickle
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import tensorflow as tf
import numpy as np
from pathlib import Path

# Import model classes
from model_scratch import CNN_Encoder, BahdanauAttention, RNN_Decoder
from model_pretrained import CNN_Encoder_Pretrained


class MedicalCaptioningGUI:

    def __init__(self, root):
        self.root = root
        self.root.title("Medical X-Ray Image Captioning System")
        self.root.geometry("1200x700")
        
        # Model state
        self.current_model_type = None
        self.encoder = None
        self.decoder = None
        self.tokenizer = None
        self.model_loaded = False
        
        # Model hyperparameters
        self.EMBEDDING_DIM = 256
        self.UNITS = 512
        self.VOCAB_SIZE = None
        self.INPUT_SIZE = 299
        
        # Current image
        self.current_image_path = None
        self.current_image_tensor = None
        
        # Setup UI
        self.setup_ui()
    
    def setup_ui(self):
        """Initialize all UI components."""
        
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Configure grid weights for responsive layout
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(2, weight=1)
        
        # === Left Panel: Controls ===
        left_panel = ttk.Frame(main_frame, padding="10")
        left_panel.grid(row=0, column=0, rowspan=3, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Title
        title_label = ttk.Label(
            left_panel,
            text="Medical X-Ray\nCaptioning System",
            font=("Arial", 16, "bold")
        )
        title_label.grid(row=0, column=0, pady=(0, 20))
        
        # Model Selection Frame
        model_frame = ttk.LabelFrame(left_panel, text="Model Selection", padding="10")
        model_frame.grid(row=1, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        
        self.model_var = tk.StringVar(value="scratch")
        
        scratch_radio = ttk.Radiobutton(
            model_frame,
            text="Scratch Model\n(Custom CNN)",
            variable=self.model_var,
            value="scratch",
            command=self.on_model_selection_change
        )
        scratch_radio.grid(row=0, column=0, sticky=tk.W, pady=5)
        
        pretrained_radio = ttk.Radiobutton(
            model_frame,
            text="Pretrained Model\n(ResNet50V2/DenseNet121)",
            variable=self.model_var,
            value="pretrained",
            command=self.on_model_selection_change
        )
        pretrained_radio.grid(row=1, column=0, sticky=tk.W, pady=5)
        
        # Decoding Strategy Selection Frame (NEW)
        decode_frame = ttk.LabelFrame(left_panel, text="Decoding Strategy", padding="10")
        decode_frame.grid(row=2, column=0, sticky=(tk.W, tk.E), pady=(0, 10))
        
        self.decode_var = tk.StringVar(value="beam")
        
        greedy_radio = ttk.Radiobutton(
            decode_frame,
            text="Greedy Search\n(Fast, repetitive)",
            variable=self.decode_var,
            value="greedy"
        )
        greedy_radio.grid(row=0, column=0, sticky=tk.W, pady=5)
        
        beam_radio = ttk.Radiobutton(
            decode_frame,
            text="Beam Search\n(Better quality)",
            variable=self.decode_var,
            value="beam"
        )
        beam_radio.grid(row=1, column=0, sticky=tk.W, pady=5)
        
        # Beam width control
        beam_width_frame = ttk.Frame(decode_frame)
        beam_width_frame.grid(row=2, column=0, sticky=(tk.W, tk.E), pady=5)
        
        ttk.Label(beam_width_frame, text="Beam Width:").grid(row=0, column=0, sticky=tk.W)
        
        self.beam_width_var = tk.IntVar(value=3)
        beam_width_spinbox = ttk.Spinbox(
            beam_width_frame,
            from_=1,
            to=10,
            textvariable=self.beam_width_var,
            width=5
        )
        beam_width_spinbox.grid(row=0, column=1, padx=(5, 0))
        
        # Load Model Button
        load_btn = ttk.Button(
            left_panel,
            text="Load Model Weights",
            command=self.load_model_weights
        )
        load_btn.grid(row=3, column=0, pady=10, sticky=(tk.W, tk.E))
        
        # Model Status Label
        self.status_label = ttk.Label(
            left_panel,
            text="Status: No model loaded",
            foreground="red",
            font=("Arial", 9)
        )
        self.status_label.grid(row=4, column=0, pady=5)
        
        # Image Upload Frame
        image_frame = ttk.LabelFrame(left_panel, text="Image Input", padding="10")
        image_frame.grid(row=5, column=0, sticky=(tk.W, tk.E), pady=(10, 10))
        
        upload_btn = ttk.Button(
            image_frame,
            text="Upload X-Ray Image",
            command=self.upload_image
        )
        upload_btn.grid(row=0, column=0, pady=5, sticky=(tk.W, tk.E))
        
        self.image_path_label = ttk.Label(
            image_frame,
            text="No image selected",
            font=("Arial", 8),
            foreground="gray"
        )
        self.image_path_label.grid(row=1, column=0, pady=5)
        
        # Generate Report Button
        generate_btn = ttk.Button(
            left_panel,
            text="Generate Report",
            command=self.generate_report,
            state="disabled"
        )
        generate_btn.grid(row=6, column=0, pady=10, sticky=(tk.W, tk.E))
        self.generate_btn = generate_btn
        
        # === Right Panel: Display ===
        display_frame = ttk.Frame(main_frame, padding="10")
        display_frame.grid(row=0, column=1, rowspan=3, sticky=(tk.W, tk.E, tk.N, tk.S))
        display_frame.columnconfigure(0, weight=1)
        display_frame.columnconfigure(1, weight=1)
        display_frame.rowconfigure(0, weight=1)
        
        # Image Display (Left Side)
        image_display_frame = ttk.LabelFrame(display_frame, text="X-Ray Image", padding="10")
        image_display_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(0, 5))
        image_display_frame.columnconfigure(0, weight=1)
        image_display_frame.rowconfigure(0, weight=1)
        
        self.image_canvas = tk.Canvas(
            image_display_frame,
            bg="white",
            width=400,
            height=400
        )
        self.image_canvas.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Report Display (Right Side)
        report_frame = ttk.LabelFrame(display_frame, text="Generated Medical Report", padding="10")
        report_frame.grid(row=0, column=1, sticky=(tk.W, tk.E, tk.N, tk.S), padx=(5, 0))
        report_frame.columnconfigure(0, weight=1)
        report_frame.rowconfigure(0, weight=1)
        
        # Text widget with scrollbar
        text_frame = ttk.Frame(report_frame)
        text_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        text_frame.columnconfigure(0, weight=1)
        text_frame.rowconfigure(0, weight=1)
        
        self.report_text = tk.Text(
            text_frame,
            wrap=tk.WORD,
            font=("Arial", 11),
            bg="white",
            fg="black",
            padx=10,
            pady=10
        )
        self.report_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        scrollbar = ttk.Scrollbar(text_frame, orient="vertical", command=self.report_text.yview)
        scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        self.report_text.configure(yscrollcommand=scrollbar.set)
        
        # Initialize with placeholder text
        self.report_text.insert("1.0", "Generated medical report will appear here...")
        self.report_text.config(state="disabled")
    
    def on_model_selection_change(self):
        """Handle model type change - require reloading weights."""
        self.model_loaded = False
        self.status_label.config(
            text="Status: Model selection changed. Please load weights.",
            foreground="orange"
        )
        self.generate_btn.config(state="disabled")
    
    def load_model_weights(self):
        """Load model architecture and weights from checkpoint directory."""
        model_type = self.model_var.get()
        
        # Open directory selection dialog
        checkpoint_dir = filedialog.askdirectory(
            title=f"Select {model_type.capitalize()} Model Checkpoint Directory"
        )
        
        if not checkpoint_dir:
            return
        
        try:
            # Find and load tokenizer file
            tokenizer_path = None
            for ext in ['.pickle', '.pkl']:
                potential_path = os.path.join(checkpoint_dir, f'tokenizer{ext}')
                if os.path.exists(potential_path):
                    tokenizer_path = potential_path
                    break
            
            if not tokenizer_path:
                # Try alternative naming conventions
                for name in ['tokenizer.pickle', 'tokenizer.pkl', 'tokenizer (2).pkl']:
                    potential_path = os.path.join(checkpoint_dir, name)
                    if os.path.exists(potential_path):
                        tokenizer_path = potential_path
                        break
            
            if not tokenizer_path:
                raise FileNotFoundError("Tokenizer file not found in checkpoint directory")
            
            # Load tokenizer
            with open(tokenizer_path, 'rb') as f:
                self.tokenizer = pickle.load(f)
            
            # Determine vocabulary size from tokenizer
            if hasattr(self.tokenizer, 'word_index'):
                self.VOCAB_SIZE = len(self.tokenizer.word_index) + 1
            elif isinstance(self.tokenizer, list):
                self.VOCAB_SIZE = len(self.tokenizer)
            else:
                self.VOCAB_SIZE = getattr(self.tokenizer, 'vocab_size', 10000)
            
            # Build model architecture based on selected type
            if model_type == 'scratch':
                self.encoder = CNN_Encoder(embedding_dim=self.EMBEDDING_DIM)
                self.decoder = RNN_Decoder(
                    embedding_dim=self.EMBEDDING_DIM,
                    units=self.UNITS,
                    vocab_size=self.VOCAB_SIZE,
                    rnn_type='lstm'
                )
                self.INPUT_SIZE = 299
                
            elif model_type == 'pretrained':
                # Try ResNet50V2 first, fallback to DenseNet121
                try:
                    self.encoder = CNN_Encoder_Pretrained(
                        embedding_dim=self.EMBEDDING_DIM,
                        backbone='resnet50v2',
                        fine_tune=False,
                        input_shape=(224, 224, 3)
                    )
                    self.INPUT_SIZE = 224
                except:
                    self.encoder = CNN_Encoder_Pretrained(
                        embedding_dim=self.EMBEDDING_DIM,
                        backbone='densenet121',
                        fine_tune=False,
                        input_shape=(224, 224, 3)
                    )
                    self.INPUT_SIZE = 224
                
                self.decoder = RNN_Decoder(
                    embedding_dim=self.EMBEDDING_DIM,
                    units=self.UNITS,
                    vocab_size=self.VOCAB_SIZE,
                    rnn_type='lstm'
                )
            
            # Build model with dummy forward pass to initialize weights
            dummy_img = tf.zeros((1, self.INPUT_SIZE, self.INPUT_SIZE, 3))
            dummy_features = self.encoder(dummy_img, training=False)
            dummy_states = self.decoder.reset_state(batch_size=1)
            dummy_hidden = dummy_states[0]
            dummy_carry = dummy_states[1] if len(dummy_states) > 1 else None
            
            # Get start token for dummy pass
            if hasattr(self.tokenizer, 'word_index'):
                start_token = self.tokenizer.word_index.get('<start>', 1)
            else:
                start_token = 1
            
            dummy_token = tf.constant([[start_token]])
            self.decoder(dummy_token, dummy_features, dummy_hidden, dummy_carry, training=False)
            
            # Find and load weight files
            encoder_weights_path = None
            decoder_weights_path = None
            
            # Try different naming conventions for encoder
            for enc_name in ['encoder_weights.weights.h5', 'encoder_weights.h5', 'encoder.h5']:
                potential_path = os.path.join(checkpoint_dir, enc_name)
                if os.path.exists(potential_path):
                    encoder_weights_path = potential_path
                    break
            
            # Try different naming conventions for decoder
            for dec_name in ['decoder_weights.weights.h5', 'decoder_weights.h5', 'decoder.h5']:
                potential_path = os.path.join(checkpoint_dir, dec_name)
                if os.path.exists(potential_path):
                    decoder_weights_path = potential_path
                    break
            
            # Check if separate weights exist, otherwise show warning
            if not encoder_weights_path or not decoder_weights_path:
                for model_name in ['chest_xray_model (2).h5', 'model.h5', 'chest_xray_model.h5']:
                    potential_path = os.path.join(checkpoint_dir, model_name)
                    if os.path.exists(potential_path):
                        messagebox.showwarning(
                            "Warning",
                            "Full model file found but separate encoder/decoder weights expected.\n"
                            "Please ensure encoder_weights.h5 and decoder_weights.h5 exist."
                        )
                        return
            
            if encoder_weights_path and decoder_weights_path:
                self.encoder.load_weights(encoder_weights_path)
                self.decoder.load_weights(decoder_weights_path)
            else:
                raise FileNotFoundError("Encoder or decoder weights not found")
            
            # Update state
            self.model_loaded = True
            self.current_model_type = model_type
            
            self.status_label.config(
                text=f"Status: {model_type.capitalize()} model loaded successfully",
                foreground="green"
            )
            
            # Enable generate button if image is loaded
            if self.current_image_path:
                self.generate_btn.config(state="normal")
            
            messagebox.showinfo("Success", "Model loaded successfully!")
            
        except Exception as e:
            error_msg = f"Error loading model: {str(e)}"
            self.status_label.config(text=error_msg, foreground="red")
            messagebox.showerror("Error", error_msg)
            self.model_loaded = False
    
    def upload_image(self):
        """Upload and display X-ray image."""
        file_path = filedialog.askopenfilename(
            title="Select X-Ray Image",
            filetypes=[
                ("Image files", "*.png *.jpg *.jpeg *.bmp *.tiff"),
                ("All files", "*.*")
            ]
        )
        
        if not file_path:
            return
        
        try:
            # Load image for display
            img = Image.open(file_path)
            
            # Resize for display while maintaining aspect ratio
            display_size = (400, 400)
            img.thumbnail(display_size, Image.Resampling.LANCZOS)
            
            # Convert to PhotoImage
            photo = ImageTk.PhotoImage(img)
            
            # Update canvas
            self.image_canvas.delete("all")
            self.image_canvas.create_image(
                display_size[0] // 2,
                display_size[1] // 2,
                image=photo,
                anchor=tk.CENTER
            )
            self.image_canvas.image = photo  # Keep reference to prevent garbage collection
            
            # Store path and preprocess for model
            self.current_image_path = file_path
            self.image_path_label.config(
                text=os.path.basename(file_path),
                foreground="black"
            )
            
            # Preprocess image for model
            self.preprocess_image(file_path)
            
            # Enable generate button if model is loaded
            if self.model_loaded:
                self.generate_btn.config(state="normal")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load image: {str(e)}")
    
    def preprocess_image(self, image_path):
        """Preprocess image for model input."""
        
        # Read and decode image
        img = tf.io.read_file(image_path)
        
        if image_path.lower().endswith('.png'):
            img = tf.image.decode_png(img, channels=3)
        else:
            img = tf.image.decode_jpeg(img, channels=3)
        
        # Convert to float32 and normalize to [0, 1]
        img = tf.image.convert_image_dtype(img, tf.float32)
        
        # Resize to model input size
        img = tf.image.resize(img, (self.INPUT_SIZE, self.INPUT_SIZE))
        
        # Apply appropriate normalization based on model type
        if self.current_model_type == 'pretrained':
            # ImageNet preprocessing for pretrained models
            img = tf.keras.applications.resnet_v2.preprocess_input(img * 255.0)
        else:
            # Normalize to [-1, 1] for scratch model
            img = (img * 2.0) - 1.0
        
        # Add batch dimension: [H, W, 3] -> [1, H, W, 3]
        img = tf.expand_dims(img, 0)
        
        self.current_image_tensor = img
        return img
    
    def generate_report(self):
        """Generate medical report using selected decoding strategy."""
        if not self.model_loaded:
            messagebox.showwarning("Warning", "Please load a model first.")
            return
        
        if not self.current_image_path:
            messagebox.showwarning("Warning", "Please upload an image first.")
            return
        
        try:
            # Update status
            self.status_label.config(text="Status: Generating report...", foreground="blue")
            self.root.update()
            
            # Preprocess image if not already done
            if self.current_image_tensor is None:
                self.preprocess_image(self.current_image_path)
            
            # Encode image features
            features = self.encoder(self.current_image_tensor, training=False)
            
            # Get tokenizer information
            if hasattr(self.tokenizer, 'word_index'):
                start_token = self.tokenizer.word_index.get('<start>', 1)
                end_token = self.tokenizer.word_index.get('<end>', 2)
                index_to_word = self.tokenizer.index_word
            else:
                start_token = 1
                end_token = 2
                index_to_word = {i: word for i, word in enumerate(self.tokenizer)}
            
            # Choose decoding strategy based on UI selection
            if self.decode_var.get() == "beam":
                result = self.beam_search_decode(
                    features, start_token, end_token, index_to_word, 
                    beam_width=self.beam_width_var.get()
                )
            else:
                result = self.greedy_decode(
                    features, start_token, end_token, index_to_word