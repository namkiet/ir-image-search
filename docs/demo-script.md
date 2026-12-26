# Video Demo Recording Script (~2 minutes)

Follow these steps while screen-recording (e.g., OBS Studio or Windows Game Bar `Win + G`) and include the resulting `.mp4` inside `24125013.zip`.

1. **Startup (10s)**
   - Show the terminal running `uv run python -m ir_search.app`.
   - Open `http://127.0.0.1:7860` showing the initial catalog gallery.
2. **Text Query (25s)**
   - Type `sunset over the ocean` and click **Search**.
   - Show the latency, modality summary, and ranked thumbnails.
   - Click one result thumbnail to display its similarity score and Wikimedia Commons source link.
3. **Category Filter & Another Query (20s)**
   - Click an example query (`red sports car on road` or `cute cat portrait`).
   - Switch **Category Filter** to a specific category (e.g. `animals`) and show filtered top-K results.
4. **Sketch Query (30s)**
   - Open the **Sketch Canvas** tab.
   - Draw a simple shape (e.g., a yellow/orange sun or a simple cat/house/tree outline).
   - Clear the text box (or keep a guiding phrase), adjust **Sketch Weight**, and click **Search**.
5. **Combined Multimodal Query (25s)**
   - Combine a **Text Query** (e.g., `night`) with a **Reference Image** upload or **Sketch**.
   - Adjust the **Text Weight** and **Image/Sketch Weight** sliders and run **Search** to show how fusion shifts the ranking.
6. **Wrap-Up (10s)**
   - Mention the retrieval core (quantized ONNX CLIP ViT-B/32, embeddings-only index of Wikimedia Commons URLs) and briefly show `report/main.pdf`.
