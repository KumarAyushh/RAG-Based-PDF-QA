# ProjectVecDB - RAG-based PDF Question Answering System

A Retrieval-Augmented Generation (RAG) application that enables intelligent question-answering from PDF documents using vector embeddings and Google's Gemini AI.

## Overview

This project implements a complete RAG pipeline that:
- Loads and processes PDF documents
- Splits text into manageable chunks
- Generates embeddings using Google's Gemini AI
- Stores vectors in Pinecone vector database
- Retrieves relevant context for user queries
- Generates accurate answers using LangChain and Gemini 2.5 Flash

## Features

- **PDF Document Processing**: Automated PDF loading and text extraction using LangChain's PDFLoader
- **Intelligent Text Chunking**: RecursiveCharacterTextSplitter with configurable chunk size and overlap
- **Vector Embeddings**: Google Gemini's embedding-001 model (768-dimensional vectors)
- **Vector Database**: Pinecone integration for efficient similarity search
- **RAG Pipeline**: Complete retrieval and generation workflow using LangChain
- **Context-Aware Responses**: Answers based solely on document content

## Tech Stack

- **Runtime**: Node.js (ES Modules)
- **AI/ML**:
  - Google Generative AI (Gemini 2.5 Flash)
  - Google Generative AI Embeddings (embedding-001)
- **Vector Database**: Pinecone
- **Framework**: LangChain
  - @langchain/community
  - @langchain/core
  - @langchain/google-genai
  - @langchain/pinecone
  - @langchain/textsplitters
- **Document Processing**: pdf-parse, PDFLoader
- **Environment Management**: dotenv

## Prerequisites

- Node.js (v16 or higher)
- Pinecone account and API key
- Google AI API key (for Gemini)
- npm or yarn package manager

## Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd ProjectVecDB
```

2. Install dependencies:
```bash
npm install
```

3. Create a `.env` file in the root directory:
```env
GEMINI_API_KEY=your_gemini_api_key
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX_NAME=your_index_name
PINECONE_HOST=your_pinecone_host
```

## Project Structure

```
ProjectVecDB/
├── Document/
│   └── budget_speech.pdf    # Sample PDF document
├── index.js                 # Main application file
├── package.json            # Node.js dependencies
├── requirments.txt         # Python dependencies (reference)
├── notes.txt              # Development notes
└── .env                   # Environment variables (create this)
```

## Usage

1. Place your PDF document in the `Document/` folder
2. Update the PDF path in [index.js](index.js) if needed
3. Run the application:
```bash
node index.js
```

The script will:
- Load the PDF document
- Split text into chunks (default: 400 characters, 50 overlap)
- Generate embeddings for each chunk
- Store vectors in Pinecone
- Execute a sample query and return an AI-generated answer

## Configuration

### Text Chunking
Modify chunk parameters in the `chunkDocs` function:
```javascript
chunkSize: 400,  // Characters per chunk
chunkOverlap: 50 // Overlap between chunks
```

### Query Parameters
Adjust retrieval settings:
```javascript
topK = 2  // Number of similar documents to retrieve
```

### LLM Settings
Configure the Gemini model:
```javascript
temperature: 0.5  // Creativity level (0-1)
model: "gemini-2.5-flash"
```

## How It Works

1. **Document Loading**: PDFLoader extracts text from PDF files
2. **Text Splitting**: Recursive character splitter divides content into overlapping chunks
3. **Embedding Generation**: Each chunk is converted to a 768-dimensional vector using Gemini
4. **Vector Storage**: Embeddings are stored in Pinecone with metadata
5. **Query Processing**: User questions are embedded and matched against stored vectors
6. **Context Retrieval**: Top-K most similar chunks are retrieved
7. **Answer Generation**: LLM generates answers using only the retrieved context

## Example Query

```javascript
const userQuery = "What information can you tell about fiscal deficit?";
const answer = await retrieveAnswers(userQuery);
console.log("Answer:", answer);
```

## API Reference

### Main Functions

- `chunkDocs(docs, chunkSize, overlap)` - Split documents into chunks
- `createEmbedding(text)` - Generate embedding vector for text
- `retrieveQuery(query, topK)` - Retrieve similar documents from vector DB
- `retrieveAnswers(query)` - Get AI-generated answer for a query

## Environment Variables

| Variable | Description |
|----------|-------------|
| `GEMINI_API_KEY` | Google AI API key for Gemini models |
| `PINECONE_API_KEY` | Pinecone database API key |
| `PINECONE_INDEX_NAME` | Name of your Pinecone index |
| `PINECONE_HOST` | Pinecone host URL |

## Notes

- The project uses ES modules (`"type": "module"` in package.json)
- Embeddings are 768-dimensional vectors
- The system uses cosine similarity for document retrieval
- Answers are generated using ONLY the context from retrieved documents

## Dependencies

### Core Dependencies
- `@google/generative-ai` - Google Gemini AI integration
- `@langchain/*` - LangChain framework components
- `@pinecone-database/pinecone` - Pinecone vector database client
- `dotenv` - Environment variable management
- `pdf-parse` - PDF parsing library

## Future Enhancements

- Support for multiple document formats
- Web interface for queries
- Persistent conversation history
- Multi-document querying
- Advanced filtering and metadata search

## License

ISC

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Support

For issues or questions, please open an issue in the repository.
