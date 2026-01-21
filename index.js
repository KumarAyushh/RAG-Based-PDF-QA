//importing things
import dotenv from "dotenv";
dotenv.config();

//import fs from "fs/promises";
//pdf-parse is commonjs only, so we need to use createRequire to import it
//import { createRequire } from "module";
//const require = createRequire(import.meta.url); //import.meta.url is the current module file path
//const { PDFParse } = require("pdf-parse"); // Destructure PDFParse from the module

import { GoogleGenerativeAI } from "@google/generative-ai";
// import { GoogleGenerativeAIEmbeddings } from "langchain/embeddings/google";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { Document } from "@langchain/core/documents";
import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";
// import { PineconeStore } from "langchain/vectorstores/pinecone";
import { Pinecone } from "@pinecone-database/pinecone";
//import langchain from "langchain";
import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { PineconeStore } from "@langchain/pinecone";
import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import { ChatPromptTemplate } from "@langchain/core/prompts";
import { StringOutputParser } from "@langchain/core/output_parsers";



const genAI = new GoogleGenerativeAI(process.env.GEMINI_API_KEY);
const pc = new Pinecone({
  apiKey: process.env.PINECONE_API_KEY
});
const index = pc.index(
  process.env.PINECONE_INDEX_NAME,
  process.env.PINECONE_HOST
);

const llm = new ChatGoogleGenerativeAI({
  model: "gemini-2.5-flash",
  temperature: 0.5,
  apiKey: process.env.GEMINI_API_KEY,
});

const prompt = ChatPromptTemplate.fromTemplate(`
Answer the question using ONLY the context below.

Context:
{context}

Question:
{question}
`);

// Create a simple chain using LCEL (LangChain Expression Language)
const chain = prompt.pipe(llm).pipe(new StringOutputParser());

const embeddings = new GoogleGenerativeAIEmbeddings({
  model: "models/embedding-001",
  apiKey: process.env.GEMINI_API_KEY,
});

//Loading PDF document and
const loader = new PDFLoader("./Document/budget_speech.pdf");
const docs = await loader.load();
//reading document
// async function readPDF(filePath) {
//   try {
//     const fileBuffer = await fs.readFile(filePath); //raw binary data
//     const uint8Array = new Uint8Array(fileBuffer); // Convert Buffer to Uint8Array
//     const parser = new PDFParse(uint8Array); // Create instance with 'new'
//     const data = await parser.getText(); // Call getText() method
//     return data.text; //extracted text
//   } catch (error) {
//     console.log("Error reading PDF:", error);
//     console.error(error.stack);
//     return null;
//   }
// }

// const pdfText = await readPDF("./Document/budget_speech.pdf");
// if (pdfText) {
//   console.log("Extracted PDF Text:", pdfText.slice(0, 500)); //first 500 characters
//   console.log("...");
//   console.log(`Total characters extracted: ${pdfText.length}`);
// } else {
//   console.log("Failed to extract text from PDF");
// }

//divide into chunks
async function chunkDocs(docs, chunkSize = 400, overlap = 50)
{
    const textSplitter = new RecursiveCharacterTextSplitter({
        chunkSize: chunkSize,
        chunkOverlap: overlap,
    });
   


    const chunks = await textSplitter.splitDocuments(docs);
    return chunks;
}

const textChunks = await chunkDocs(docs);
console.log(`Total chunks created: ${textChunks.length}`);
console.log("Sample chunk:", textChunks[0]);

//create embeddings
async function createEmbedding(text) {
  const model = genAI.getGenerativeModel({
    model: "models/embedding-001",
  });

  const result = await model.embedContent(text);
  return result.embedding.values; // 768-d vector
}



//create vector search db in pinecone (upsert vectors)
const vectors = [];

for (let i = 0; i < textChunks.length; i++) {
  //const vector = await createEmbedding(textChunks[i]);
   const embedding = await createEmbedding(textChunks[i].pageContent);
    if (embedding.length !== 768) {
  throw new Error("Embedding dimension mismatch");
}

  vectors.push({
  id: `chunk-${i}`,
  values: embedding,
  metadata: {
    text: textChunks[i].pageContent,
    source: "budget_speech.pdf",
  },
});
  //console.log(`Embedded chunk ${i + 1}/${textChunks.length}`);
}

await index.upsert(vectors);
console.log("✅ PDF successfully indexed in Pinecone");

const vectorStore = await PineconeStore.fromExistingIndex(
  embeddings,
  {
    pineconeIndex: index,
  }
);

//cosine similarity Retrieval of result from vector DB
// 🔍 Step 1: Retrieve similar documents from Vector DB
async function retrieveQuery(query, topK = 2) {

    // Convert the user query into an embedding internally
    // and search the Vector Database (Pinecone / FAISS etc.)
    // for topK most semantically similar documents
    const results = await vectorStore.similaritySearch(query, topK);

    // results = Array of Documents
    // Each document contains:
    // - pageContent (actual text chunk)
    // - metadata (source, page number, etc.)
    return results;
}

// 🧠 Step 2: Generate answer using LLM + retrieved documents
async function retrieveAnswers(query) {

  // Fetch top relevant documents from Vector DB
  const docs = await retrieveQuery(query);

  // Format the documents into a single context string
  const context = docs.map(doc => doc.pageContent).join('\n\n');

  // Pass the context + user question to the chain
  const response = await chain.invoke({
    context: context,
    question: query,
  });
  
  // Final natural language answer generated by the LLM
  return response;
}

const userQuery ="What information can you tell about fiscal deficit?"
const answer = await retrieveAnswers(userQuery);
console.log("Answer:", answer);

//used for testing embedding creation
// const query = "budget allocation for health sector";
// const queryEmbedding = await createEmbedding(query);

// console.log("Query vector length:", queryEmbedding.length);
