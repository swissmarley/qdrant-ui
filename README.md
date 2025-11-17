# Qdrant Vector Database Manager

A Streamlit-based web application for managing Qdrant vector databases. Upload documents, create collections, and perform semantic search with ease.

## Features

- 🔗 **Easy Connection**: Connect to local or remote Qdrant instances with HTTP/HTTPS support.
- 📁 **Collection Management**: Create, view, and delete collections.
- 📄 **Document Upload**: Support for PDF, TXT, and DOCX files.
- 🤖 **Flexible Embeddings**: Choose between:
  - **TF-IDF**: A local, fast, and lightweight vectorizer.
  - **OpenAI Models**: `text-embedding-3-small` and `text-embedding-3-large` for state-of-the-art embeddings.
- 🔍 **Semantic Search**: Find similar documents using vector similarity based on the selected model.
- 📊 **Statistics**: View collection statistics and vector counts.

## Installation

1.  Clone this repository:
    ```bash
    git clone <repository-url>
    cd Qdrant-UI
    ```

2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
    This will install Streamlit, Qdrant Client, OpenAI, and other necessary libraries.

3.  Start the application:
    ```bash
    python run.py
    ```
    Or directly:
    ```bash
    streamlit run app.py
    ```

## Usage

### 1. Connect to Qdrant

1.  Open the application in your browser (usually `http://localhost:8501`).
2.  In the sidebar, enter your Qdrant connection details:
    - **Host**: Your Qdrant server host, e.g., `localhost` or a full URL like `https://your-instance.com`.
    - **Port**: Qdrant server port (e.g., `6333` for HTTP, `6334` for HTTPS).
    - **Use HTTPS**: Check this box for secure connections.
    - **API Key**: Your Qdrant API Key (if required).
3.  Click **Connect**.

### 2. Initialize Embedding Model

1.  In the sidebar, under **Embedding Model**, select your desired model from the dropdown (TF-IDF or an OpenAI model).
2.  If you choose an OpenAI model, enter your **OpenAI API Key**.
3.  Click **Initialize Embedder**. This must be done before uploading or searching.

### 3. Create Collections

1.  Go to the **📁 Collections** tab.
2.  Enter a collection name. The vector size will be automatically determined based on the initialized embedding model.
3.  Click **Create Collection**.

### 4. Upload Documents

1.  Go to the **📄 Upload Documents** tab.
2.  Select a collection.
3.  Upload your PDF, TXT, or DOCX files.
4.  Adjust the chunk size if needed.
5.  Click **Process Documents** to generate embeddings and store them in Qdrant.

### 5. Search Documents

1.  Go to the **🔍 Search** tab.
2.  Select a collection.
3.  Enter your search query.
4.  Click **Search** to find the most relevant document chunks.

## Configuration

You can create a `.env` file in the root directory to set default values for Qdrant connection:

```env
QDRANT_HOST=localhost
QDRANT_PORT=6333
QDRANT_API_KEY=your_qdrant_api_key_here
```
*Note: Your OpenAI API key should be entered directly in the UI for security.*

## Requirements

- Python 3.8+
- A running Qdrant server instance.
- An OpenAI account and API key (if using OpenAI models).
- A virtual environment (recommended).

## Troubleshooting

### Connection Issues
- Ensure your Qdrant server is running and accessible.
- Check that the host, port, and HTTPS settings match your Qdrant instance's configuration.
- Verify your API key if you are using an authenticated instance.

### Embedder Issues
- Make sure you have clicked **Initialize Embedder** after selecting a model.
- For OpenAI models, ensure your API key is correct and has sufficient credits.
- For TF-IDF, ensure `scikit-learn` is installed correctly.

## License

This project is open source and available under the MIT License.
