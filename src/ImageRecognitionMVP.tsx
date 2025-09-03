import React, { useState, useRef, useCallback } from "react";
import { AutoProcessor, AutoModelForImageTextToText, RawImage, TextStreamer } from "@huggingface/transformers";
import type { LlavaProcessor, PreTrainedModel, Tensor } from "@huggingface/transformers";

const MODEL_ID = "onnx-community/FastVLM-0.5B-ONNX";
const MAX_NEW_TOKENS = 512;

export default function ImageRecognitionMVP() {
  const [isLoaded, setIsLoaded] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<string>("");
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);

  const processorRef = useRef<LlavaProcessor | null>(null);
  const modelRef = useRef<PreTrainedModel | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const loadModel = useCallback(async () => {
    if (isLoaded) return;

    setIsLoading(true);
    setError(null);

    try {
      console.log("Loading processor...");
      processorRef.current = await AutoProcessor.from_pretrained(MODEL_ID);
      
      console.log("Loading model...");
      modelRef.current = await AutoModelForImageTextToText.from_pretrained(MODEL_ID, {
        dtype: {
          embed_tokens: "fp16",
          vision_encoder: "q4",
          decoder_model_merged: "q4",
        },
        device: "webgpu",
      });
      
      console.log("Model loaded successfully!");
      setIsLoaded(true);
    } catch (e) {
      const errorMessage = e instanceof Error ? e.message : String(e);
      setError(errorMessage);
      console.error("Error loading model:", e);
    } finally {
      setIsLoading(false);
    }
  }, [isLoaded]);

  const runInference = useCallback(async (imageFile: File): Promise<string> => {
    if (!processorRef.current || !modelRef.current) {
      throw new Error("Model not loaded");
    }

    const processor = processorRef.current;
    const model = modelRef.current;

    // Create image element to load the file
    const img = new Image();
    const imageUrl = URL.createObjectURL(imageFile);
    
    return new Promise((resolve, reject) => {
      img.onload = async () => {
        try {
          if (!canvasRef.current) {
            canvasRef.current = document.createElement("canvas");
          }
          const canvas = canvasRef.current;

          canvas.width = img.width;
          canvas.height = img.height;

          const ctx = canvas.getContext("2d", { willReadFrequently: true });
          if (!ctx) throw new Error("Could not get canvas context");

          ctx.drawImage(img, 0, 0);

          const frame = ctx.getImageData(0, 0, canvas.width, canvas.height);
          const rawImg = new RawImage(frame.data, frame.width, frame.height, 4);
          
          // Clean up the object URL
          URL.revokeObjectURL(imageUrl);
          
          const messages = [
            {
              role: "system",
              content: `You are a helpful visual AI assistant. 识别购物小票`,
            },
            { role: "user", content: `<image>Describe what you see in this image.` },
          ];
          
          const prompt = processor.apply_chat_template(messages, {
            add_generation_prompt: true,
          });
          
          const inputs = await processor(rawImg, prompt, {
            add_special_tokens: false,
          });

          let streamed = "";
          const streamer = new TextStreamer(processor.tokenizer!, {
            skip_prompt: true,
            skip_special_tokens: true,
            callback_function: (t: string) => {
              streamed += t;
              setResult(streamed.trim());
            },
          });

          const outputs = (await model.generate({
            ...inputs,
            max_new_tokens: MAX_NEW_TOKENS,
            do_sample: false,
            streamer,
            repetition_penalty: 1.2,
          })) as Tensor;

          const decoded = processor.batch_decode(outputs.slice(null, [inputs.input_ids.dims.at(-1), null]), {
            skip_special_tokens: true,
          });
          
          resolve(decoded[0].trim());
        } catch (error) {
          URL.revokeObjectURL(imageUrl);
          reject(error);
        }
      };
      
      img.onerror = () => {
        URL.revokeObjectURL(imageUrl);
        reject(new Error("Failed to load image"));
      };
      
      img.src = imageUrl;
    });
  }, []);

  const handleFileSelect = useCallback((file: File) => {
    if (file && file.type.startsWith('image/')) {
      // Create preview URL
      const url = URL.createObjectURL(file);
      setPreviewUrl(url);
      
      // Start processing
      setIsProcessing(true);
      setError(null);
      setResult("");
      
      runInference(file)
        .then((result) => {
          setResult(result);
        })
        .catch((error) => {
          const message = error instanceof Error ? error.message : String(error);
          setError(message);
          console.error("Error processing image:", error);
        })
        .finally(() => {
          setIsProcessing(false);
        });
    }
  }, [runInference]);

  const handleFileInputChange = useCallback((event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) {
      handleFileSelect(file);
    }
  }, [handleFileSelect]);

  const handleDrop = useCallback((event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    const file = event.dataTransfer.files[0];
    if (file) {
      handleFileSelect(file);
    }
  }, [handleFileSelect]);

  const handleDragOver = useCallback((event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
  }, []);

  const handleClick = useCallback(() => {
    if (!isProcessing) {
      fileInputRef.current?.click();
    }
  }, [isProcessing]);

  const handleClearImage = useCallback(() => {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      setPreviewUrl(null);
    }
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
    setResult("");
    setError(null);
  }, [previewUrl]);

  // Auto-load model on component mount
  React.useEffect(() => {
    loadModel();
  }, [loadModel]);

  return (
    <div className="min-h-screen bg-gray-900 text-white p-8">
      <div className="max-w-4xl mx-auto">
        <h1 className="text-3xl font-bold text-center mb-8">Image Recognition MVP</h1>
        
              {/* Model Status */}
        <div className="mb-6 p-4 bg-gray-800 rounded-lg">
          <div className="flex items-center justify-between">
            <span className="text-lg">Model:</span>
            <span className="">{MODEL_ID}</span>
        </div>
          
        </div>
        <div className="mb-6 p-4 bg-gray-800 rounded-lg">
          <div className="flex items-center justify-between">
            <span className="text-lg">Model Status:</span>
            {isLoading ? (
              <div className="flex items-center space-x-2">
                <div className="animate-spin rounded-full h-4 w-4 border-2 border-blue-500 border-t-transparent"></div>
                <span>Loading...</span>
              </div>
            ) : isLoaded ? (
              <span className="text-green-400">✓ Loaded</span>
            ) : (
              <span className="text-red-400">✗ Not Loaded</span>
            )}
          </div>
          {error && (
            <div className="mt-2 p-2 bg-red-900/20 border border-red-500/30 rounded text-red-400">
              {error}
            </div>
          )}
        </div>

        {/* Upload Area */}
        <div className="mb-6">
          <div
            className={`border-2 border-dashed rounded-lg p-8 text-center cursor-pointer transition-colors ${
              isProcessing ? 'border-gray-600 cursor-not-allowed opacity-50' : 'border-gray-600 hover:border-blue-500'
            }`}
            onClick={handleClick}
            onDrop={handleDrop}
            onDragOver={handleDragOver}
          >
            {previewUrl ? (
              <div className="space-y-4">
                <img
                  src={previewUrl}
                  alt="Uploaded image preview"
                  className="max-w-full max-h-64 mx-auto rounded-lg shadow-lg"
                />
                <div className="space-y-2">
                  <h3 className="text-xl font-semibold">Image Ready</h3>
                  <p className="text-gray-400">Click to upload a different image</p>
                </div>
              </div>
            ) : (
              <div className="space-y-4">
                <div className="w-16 h-16 mx-auto">
                  <svg className="w-full h-full text-blue-400" fill="currentColor" viewBox="0 0 20 20">
                    <path
                      fillRule="evenodd"
                      d="M4 3a2 2 0 00-2 2v10a2 2 0 002 2h12a2 2 0 002-2V5a2 2 0 00-2-2H4zm12 12H4l4-8 3 6 2-4 3 6z"
                      clipRule="evenodd"
                    />
                  </svg>
                </div>
                <div className="space-y-2">
                  <h3 className="text-xl font-semibold">Upload an Image</h3>
                  <p className="text-gray-400">Click to browse or drag and drop an image file</p>
                  <p className="text-sm text-gray-500">Supports JPG, PNG, GIF, WebP formats</p>
                </div>
              </div>
            )}

            {isProcessing && (
              <div className="mt-4">
                <div className="animate-spin rounded-full h-8 w-8 border-4 border-blue-500 border-t-transparent mx-auto" />
                <p className="text-gray-400 text-sm mt-2">Processing image...</p>
              </div>
            )}
          </div>

          {/* Clear button */}
          {previewUrl && !isProcessing && (
            <div className="mt-4 text-center">
              <button
                onClick={handleClearImage}
                className="px-4 py-2 bg-red-600 hover:bg-red-700 rounded-lg transition-colors"
              >
                Clear Image
              </button>
            </div>
          )}

          {/* Hidden file input */}
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            onChange={handleFileInputChange}
            className="hidden"
            disabled={isProcessing}
            aria-label="Upload image file"
            title="Upload image file"
          />
        </div>

        {/* Results */}
        {result && (
          <div className="p-6 bg-gray-800 rounded-lg">
            <h2 className="text-xl font-semibold mb-4">Recognition Result:</h2>
            <p className="text-gray-300 leading-relaxed">{result}</p>
          </div>
        )}

        {error && !isProcessing && (
          <div className="p-4 bg-red-900/20 border border-red-500/30 rounded-lg">
            <p className="text-red-400">{error}</p>
          </div>
        )}
      </div>
    </div>
  );
}
