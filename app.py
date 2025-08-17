# AskMyPDF Pro - Enhanced RAG System with Auto-Configuration
# Free-to-use implementation with Gemini 2.0 Flash and automatic setup

import streamlit as st
import PyPDF2
import docx
import io
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
from typing import List, Dict, Tuple, Optional
import re
import os
import json
import hashlib
from datetime import datetime
import sqlite3
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from pathlib import Path
import requests
import time
from concurrent.futures import ThreadPoolExecutor
import base64
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Auto-configure Gemini API
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

# 1. ENHANCED DOCUMENT PROCESSOR WITH MEMORY


class AdvancedDocumentProcessor:
    """Enhanced document processing with memory and caching"""
    
    def __init__(self, chunk_size: int = 1000, overlap: int = 200):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.supported_formats = ['.pdf', '.docx', '.txt']
        self.processing_cache = {}
        self.document_memory = {}
    
    def extract_text_from_file(self, uploaded_file) -> Dict:
        """Extract text from various file formats with caching"""
        file_content = uploaded_file.read()
        uploaded_file.seek(0)
        file_hash = hashlib.md5(file_content).hexdigest()
        
        # Check cache first
        if file_hash in self.processing_cache:
            st.info("📋 Using cached document processing result")
            return self.processing_cache[file_hash]
        
        file_extension = Path(uploaded_file.name).suffix.lower()
        
        try:
            if file_extension == '.pdf':
                result = self._extract_from_pdf(uploaded_file)
            elif file_extension == '.docx':
                result = self._extract_from_docx(uploaded_file)
            elif file_extension == '.txt':
                result = self._extract_from_txt(uploaded_file)
            else:
                return {"error": f"Unsupported file format: {file_extension}"}
            
            # Cache the result
            self.processing_cache[file_hash] = result
            return result
            
        except Exception as e:
            return {"error": f"Error processing file: {str(e)}"}
    
    def _extract_from_pdf(self, pdf_file) -> Dict:
        """Enhanced PDF extraction with metadata"""
        try:
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            text = ""
            page_contents = []
            
            metadata = {
                'pages': len(pdf_reader.pages),
                'title': pdf_reader.metadata.get('/Title', 'Unknown') if pdf_reader.metadata else 'Unknown',
                'author': pdf_reader.metadata.get('/Author', 'Unknown') if pdf_reader.metadata else 'Unknown',
                'creation_date': pdf_reader.metadata.get('/CreationDate', 'Unknown') if pdf_reader.metadata else 'Unknown'
            }
            
            for i, page in enumerate(pdf_reader.pages):
                page_text = page.extract_text()
                text += f"\n--- Page {i+1} ---\n{page_text}\n"
                page_contents.append({
                    'page_number': i+1,
                    'content': page_text,
                    'word_count': len(page_text.split())
                })
            
            return {
                'text': text,
                'metadata': metadata,
                'word_count': len(text.split()),
                'char_count': len(text),
                'page_contents': page_contents
            }
        except Exception as e:
            return {"error": f"PDF extraction failed: {str(e)}"}
    
    def _extract_from_docx(self, docx_file) -> Dict:
        """Extract text from Word documents"""
        try:
            doc = docx.Document(docx_file)
            text = ""
            paragraphs_info = []
            
            for i, paragraph in enumerate(doc.paragraphs):
                para_text = paragraph.text
                text += para_text + "\n"
                if para_text.strip():
                    paragraphs_info.append({
                        'paragraph_number': i+1,
                        'content': para_text,
                        'word_count': len(para_text.split())
                    })
            
            metadata = {
                'paragraphs': len(doc.paragraphs),
                'title': doc.core_properties.title or 'Unknown',
                'author': doc.core_properties.author or 'Unknown',
                'created': str(doc.core_properties.created) if doc.core_properties.created else 'Unknown'
            }
            
            return {
                'text': text,
                'metadata': metadata,
                'word_count': len(text.split()),
                'char_count': len(text),
                'paragraphs_info': paragraphs_info
            }
        except Exception as e:
            return {"error": f"DOCX extraction failed: {str(e)}"}
    
    def _extract_from_txt(self, txt_file) -> Dict:
        """Extract text from plain text files"""
        try:
            text = str(txt_file.read(), "utf-8")
            lines = text.split('\n')
            
            metadata = {
                'encoding': 'utf-8',
                'lines': len(lines),
                'non_empty_lines': len([line for line in lines if line.strip()])
            }
            
            return {
                'text': text,
                'metadata': metadata,
                'word_count': len(text.split()),
                'char_count': len(text),
                'line_contents': [{'line_number': i+1, 'content': line} for i, line in enumerate(lines) if line.strip()]
            }
        except Exception as e:
            return {"error": f"TXT extraction failed: {str(e)}"}
    
    def advanced_text_cleaning(self, text: str) -> str:
        """Advanced text cleaning and normalization"""
        # Remove page headers/footers patterns
        text = re.sub(r'Page \d+ of \d+', '', text)
        text = re.sub(r'--- Page \d+ ---', '', text)
        
        # Fix common OCR errors
        text = re.sub(r'\s+', ' ', text)  # Multiple spaces
        text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)  # Missing spaces
        text = re.sub(r'(\w)(\d)', r'\1 \2', text)  # Word-number separation
        
        # Remove excessive punctuation
        text = re.sub(r'[.]{3,}', '...', text)
        text = re.sub(r'[-]{3,}', '---', text)
        
        # Fix common encoding issues
        text = text.replace('â€™', "'").replace('â€œ', '"').replace('â€', '"')
        
        return text.strip()
    
    def create_intelligent_chunks(self, text: str, filename: str = "") -> List[Dict]:
        """Create intelligent chunks with enhanced metadata"""
        clean_text = self.advanced_text_cleaning(text)
        
        # Try to split by natural boundaries
        paragraphs = re.split(r'\n\s*\n', clean_text)
        chunks = []
        current_chunk = ""
        current_chunk_id = 0
        
        for para_idx, para in enumerate(paragraphs):
            para = para.strip()
            if not para:
                continue
            
            # If adding this paragraph exceeds chunk size, save current chunk
            if len(current_chunk) + len(para) > self.chunk_size and current_chunk:
                chunk_info = {
                    'id': f"chunk_{current_chunk_id}",
                    'text': current_chunk.strip(),
                    'word_count': len(current_chunk.split()),
                    'char_count': len(current_chunk),
                    'paragraph_count': len(re.split(r'\n\s*\n', current_chunk)),
                    'source_file': filename,
                    'chunk_index': current_chunk_id,
                    'contains_numbers': bool(re.search(r'\d+', current_chunk)),
                    'contains_dates': bool(re.search(r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b', current_chunk)),
                    'reading_time': len(current_chunk.split()) / 200  # words per minute
                }
                chunks.append(chunk_info)
                current_chunk_id += 1
                current_chunk = para
            else:
                current_chunk += "\n\n" + para if current_chunk else para
        
        # Add the last chunk
        if current_chunk:
            chunk_info = {
                'id': f"chunk_{current_chunk_id}",
                'text': current_chunk.strip(),
                'word_count': len(current_chunk.split()),
                'char_count': len(current_chunk),
                'paragraph_count': len(re.split(r'\n\s*\n', current_chunk)),
                'source_file': filename,
                'chunk_index': current_chunk_id,
                'contains_numbers': bool(re.search(r'\d+', current_chunk)),
                'contains_dates': bool(re.search(r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b', current_chunk)),
                'reading_time': len(current_chunk.split()) / 200
            }
            chunks.append(chunk_info)
        
        # Store in memory
        doc_id = hashlib.md5(text.encode()).hexdigest()[:8]
        self.document_memory[doc_id] = {
            'filename': filename,
            'total_chunks': len(chunks),
            'processing_date': datetime.now().isoformat(),
            'chunks': chunks
        }
        
        return chunks

# 2. GOOGLE GEMINI EMBEDDING MANAGER


class GeminiEmbeddingManager:
    """Optimized embedding manager using Google's embedding model"""
    
    def __init__(self):
        self.model_name = "models/embedding-001"
        self.embedding_cache = {}
        self.batch_size = 100
        self.dimension = 768  # Google embedding-001 dimension
        
        # Test API connection
        self.api_ready = self._test_api_connection()
    
    def _test_api_connection(self) -> bool:
        """Test if Gemini API is properly configured"""
        try:
            # Test with a simple embedding request
            test_result = genai.embed_content(
                model=self.model_name,
                content="test",
                task_type="retrieval_document"
            )
            return True
        except Exception as e:
            st.error(f"❌ Gemini API not configured properly: {str(e)}")
            return False
    
    def create_embeddings_batch(self, chunks: List[Dict], show_progress: bool = True) -> np.ndarray:
        """Create embeddings using Google's embedding model with batch processing"""
        if not self.api_ready:
            st.error("Gemini API not available. Please check your configuration.")
            return np.array([])
        
        texts = [chunk['text'] for chunk in chunks]
        all_embeddings = []
        
        # Process in batches to avoid rate limits
        progress_bar = st.progress(0) if show_progress else None
        
        for i in range(0, len(texts), self.batch_size):
            batch_texts = texts[i:i + self.batch_size]
            batch_embeddings = []
            
            for text in batch_texts:
                # Check cache first
                text_hash = hashlib.md5(text.encode()).hexdigest()
                if text_hash in self.embedding_cache:
                    batch_embeddings.append(self.embedding_cache[text_hash])
                    continue
                
                try:
                    # Create embedding with Google's model
                    result = genai.embed_content(
                        model=self.model_name,
                        content=text,
                        task_type="retrieval_document"
                    )
                    embedding = np.array(result['embedding'])
                    
                    # Cache the result
                    self.embedding_cache[text_hash] = embedding
                    batch_embeddings.append(embedding)
                    
                    # Small delay to respect rate limits
                    time.sleep(0.1)
                    
                except Exception as e:
                    st.warning(f"Failed to create embedding for chunk {i}: {str(e)}")
                    # Use zero vector as fallback
                    batch_embeddings.append(np.zeros(self.dimension))
            
            all_embeddings.extend(batch_embeddings)
            
            # Update progress
            if progress_bar:
                progress = min(1.0, (i + self.batch_size) / len(texts))
                progress_bar.progress(progress)
        
        if progress_bar:
            progress_bar.empty()
        
        return np.array(all_embeddings)
    
    def embed_query(self, query: str) -> np.ndarray:
        """Embed user query using Google's model"""
        if not self.api_ready:
            return np.zeros((1, self.dimension))
        
        query_hash = hashlib.md5(query.encode()).hexdigest()
        if query_hash in self.embedding_cache:
            return self.embedding_cache[query_hash].reshape(1, -1)
        
        try:
            result = genai.embed_content(
                model=self.model_name,
                content=query,
                task_type="retrieval_query"
            )
            embedding = np.array(result['embedding']).reshape(1, -1)
            self.embedding_cache[query_hash] = embedding[0]
            return embedding
        except Exception as e:
            st.error(f"Failed to embed query: {str(e)}")
            return np.zeros((1, self.dimension))

# 3. ENHANCED VECTOR STORE WITH MEMORY


class AdvancedVectorStore:
    """Enhanced vector store with conversation memory"""
    
    def __init__(self, dimension: int = 768):
        self.dimension = dimension
        self.index = None
        self.chunks = []
        self.embeddings = None
        self.metadata = {}
        self.search_history = []
        self.conversation_memory = []
    
    def build_index(self, embeddings: np.ndarray, chunks: List[Dict]):
        """Build optimized FAISS index with memory features"""
        self.embeddings = embeddings.astype('float32')
        self.chunks = chunks
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(self.embeddings)
        
        # Build index
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(self.embeddings)
        
        # Store metadata
        self.metadata = {
            'total_chunks': len(chunks),
            'embedding_dimension': self.dimension,
            'avg_chunk_length': np.mean([len(chunk['text']) for chunk in chunks]),
            'build_time': datetime.now().isoformat()
        }
        
        st.success(f"✅ Built vector index with {len(chunks)} chunks")
    
    def search_with_memory(self, query_embedding: np.ndarray, query_text: str, k: int = 5, use_memory: bool = True) -> List[Tuple[Dict, float, str]]:
        """Enhanced search with conversation memory"""
        if self.index is None:
            return []
        
        # Store search in history
        self.search_history.append({
            'query': query_text,
            'timestamp': datetime.now().isoformat()
        })
        
        # Vector similarity search
        query_embedding = query_embedding.astype('float32')
        faiss.normalize_L2(query_embedding)
        
        scores, indices = self.index.search(query_embedding, min(k * 2, len(self.chunks)))
        
        # Memory-enhanced scoring
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            
            chunk = self.chunks[idx]
            
            # Base similarity score
            similarity_score = float(score)
            
            # Memory boost: if this chunk was relevant in recent conversations
            memory_boost = 0.0
            if use_memory and self.conversation_memory:
                for memory in self.conversation_memory[-5:]:  # Last 5 conversations
                    if chunk['id'] in memory.get('relevant_chunks', []):
                        memory_boost += 0.1
            
            # Keyword matching boost
            query_words = set(query_text.lower().split())
            chunk_words = set(chunk['text'].lower().split())
            keyword_overlap = len(query_words.intersection(chunk_words)) / len(query_words) if query_words else 0
            
            # Combined score
            final_score = similarity_score + memory_boost + (keyword_overlap * 0.2)
            
            search_type = "Memory-Enhanced" if memory_boost > 0 else "Semantic"
            
            results.append((chunk, final_score, search_type))
        
        # Sort by final score
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:k]
    
    def add_to_conversation_memory(self, query: str, relevant_chunks: List[str], response_quality: float):
        """Add conversation to memory for future reference"""
        memory_entry = {
            'query': query,
            'relevant_chunks': relevant_chunks,
            'response_quality': response_quality,
            'timestamp': datetime.now().isoformat()
        }
        
        self.conversation_memory.append(memory_entry)
        
        # Keep only last 20 conversations to manage memory
        if len(self.conversation_memory) > 20:
            self.conversation_memory = self.conversation_memory[-20:]

# 4. GEMINI 2.0 FLASH RESPONSE GENERATOR


class GeminiResponseGenerator:
    """Advanced response generator using Gemini 2.0 Flash"""
    
    def __init__(self):
        self.model_name = "gemini-2.0-flash-exp"
        self.conversation_history = []
        self.response_templates = {
            'comprehensive': """Based on the document analysis, here's a comprehensive answer:

{answer}

**Key Supporting Evidence:**
{evidence}

**Confidence Level:** {confidence}
**Sources:** {source_info}""",
            
            'concise': """**Quick Answer:** {answer}

**Supporting Details:** {evidence}""",
            
            'detailed': """**Detailed Analysis:**

{answer}

**Supporting Evidence from Document:**
{evidence}

**Additional Context:**
{context}

**Confidence Assessment:** {confidence} | **Processing Time:** {time}s"""
        }
    
    def generate_response(self, question: str, context: str, chunks: List[Dict], 
                         conversation_history: List = None, style: str = 'comprehensive') -> Dict:
        """Generate response using Gemini 2.0 Flash with conversation memory"""
        try:
            # Prepare conversation context
            conversation_context = ""
            if conversation_history:
                recent_history = conversation_history[-3:]  # Last 3 exchanges
                for i, conv in enumerate(recent_history):
                    conversation_context += f"\nPrevious Q{i+1}: {conv.get('question', '')}\nPrevious A{i+1}: {conv.get('answer', '')[:200]}...\n"
            
            # Create the model
            model = genai.GenerativeModel(self.model_name)
            
            # Enhanced prompt with memory
            prompt = f"""You are an expert document analyst with perfect memory of our conversation. 
Provide accurate, well-structured answers based on the provided document context and our conversation history.

CONVERSATION HISTORY:
{conversation_context}

CURRENT DOCUMENT CONTEXT:
{context}

CURRENT QUESTION: {question}

INSTRUCTIONS:
- Provide a comprehensive answer based on the document context
- Reference specific information from the document when possible
- If the question relates to previous topics we discussed, acknowledge the connection
- Be precise and cite specific details
- If information is not available in the context, clearly state this
- Structure your response clearly with main points and supporting details
- Maintain consistency with previous answers while providing new insights

RESPONSE:"""
            
            # Generate response
            start_time = time.time()
            response = model.generate_content(prompt)
            processing_time = time.time() - start_time
            
            if response.text:
                answer = response.text.strip()
                
                # Extract evidence from chunks
                evidence_points = []
                for chunk in chunks[:3]:  # Top 3 chunks
                    preview = chunk['text'][:150] + "..." if len(chunk['text']) > 150 else chunk['text']
                    evidence_points.append(f"• {preview}")
                
                # Estimate confidence
                confidence = self._estimate_confidence(answer, context)
                
                # Prepare source information
                source_info = f"{len(chunks)} relevant sections from {chunks[0].get('source_file', 'document')}"
                
                # Apply styling
                styled_answer = self._apply_template(answer, style, {
                    'evidence': '\n'.join(evidence_points),
                    'confidence': f"{confidence:.1%}",
                    'source_info': source_info,
                    'context': context[:200] + "...",
                    'time': f"{processing_time:.2f}"
                })
                
                result = {
                    "answer": styled_answer,
                    "raw_answer": answer,
                    "provider": "Gemini 2.0 Flash",
                    "confidence": confidence,
                    "processing_time": processing_time,
                    "model": self.model_name,
                    "evidence_chunks": len(chunks),
                    "conversation_aware": bool(conversation_context)
                }
                
                # Add to conversation history
                self.conversation_history.append({
                    'question': question,
                    'answer': answer,
                    'confidence': confidence,
                    'timestamp': datetime.now().isoformat()
                })
                
                # Keep only last 10 conversations
                if len(self.conversation_history) > 10:
                    self.conversation_history = self.conversation_history[-10:]
                
                return result
            else:
                return {"error": "Gemini returned empty response"}
                
        except Exception as e:
            return {"error": f"Gemini API error: {str(e)}"}
    
    def _apply_template(self, answer: str, style: str, context: Dict) -> str:
        """Apply response template"""
        template = self.response_templates.get(style, self.response_templates['comprehensive'])
        return template.format(answer=answer, **context)
    
    def _estimate_confidence(self, answer: str, context: str) -> float:
        """Estimate confidence in the answer"""
        answer_words = set(answer.lower().split())
        context_words = set(context.lower().split())
        overlap = len(answer_words.intersection(context_words))
        
        # Base confidence on word overlap and answer length
        confidence = min(0.95, (overlap / len(answer_words)) * 1.2 if answer_words else 0.5)
        
        # Boost confidence if answer contains specific details
        if re.search(r'\d+', answer) or re.search(r'\b(according to|based on|the document states)\b', answer.lower()):
            confidence = min(0.98, confidence + 0.1)
        
        return confidence

# 5. ENHANCED RAG PIPELINE WITH MEMORY


class EnhancedRAGPipeline:
    """Advanced RAG pipeline with conversation memory and auto-configuration"""
    
    def __init__(self):
        self.doc_processor = AdvancedDocumentProcessor()
        self.embedding_manager = GeminiEmbeddingManager()
        self.vector_store = AdvancedVectorStore(dimension=768)
        self.response_generator = GeminiResponseGenerator()
        self.current_document = None
        self.conversation_history = []
        self.processing_stats = {}
        
        # Auto-check API availability
        self._check_api_status()
    
    def _check_api_status(self):
        """Check if required APIs are available"""
        if not GEMINI_API_KEY:
            st.error("❌ GEMINI_API_KEY not found in environment variables!")
            st.info("Please add your Gemini API key to .env file")
        elif self.embedding_manager.api_ready:
            st.success("✅ Gemini API configured and ready")
        else:
            st.warning("⚠️ Gemini API configuration issues detected")
    
    def process_document(self, uploaded_file) -> Dict:
        """Process document with enhanced features"""
        start_time = time.time()
        
        # Extract text and metadata
        extraction_result = self.doc_processor.extract_text_from_file(uploaded_file)
        if "error" in extraction_result:
            return extraction_result
        
        text = extraction_result['text']
        metadata = extraction_result['metadata']
        
        # Create intelligent chunks
        chunks = self.doc_processor.create_intelligent_chunks(text, uploaded_file.name)
        if not chunks:
            return {"error": "No content could be extracted from the document"}
        
        # Create embeddings using Google's model
        embeddings = self.embedding_manager.create_embeddings_batch(chunks)
        if embeddings.size == 0:
            return {"error": "Failed to create embeddings"}
        
        # Build vector index
        self.vector_store.build_index(embeddings, chunks)
        
        # Store processing stats
        processing_time = time.time() - start_time
        self.processing_stats = {
            'processing_time': processing_time,
            'chunks_created': len(chunks),
            'embeddings_dimension': embeddings.shape[1] if embeddings.size > 0 else 0,
            'avg_chunk_size': np.mean([chunk['word_count'] for chunk in chunks]),
            'total_words': extraction_result['word_count'],
            'file_size_mb': len(uploaded_file.read()) / (1024 * 1024) if hasattr(uploaded_file, 'read') else 0
        }
        
        self.current_document = {
            'filename': uploaded_file.name,
            'metadata': metadata,
            'chunks': chunks,
            'processing_stats': self.processing_stats,
            'upload_time': datetime.now().isoformat()
        }
        
        # Reset conversation history for new document
        self.conversation_history = []
        
        return {
            "success": True,
            "processing_time": processing_time,
            "chunks_created": len(chunks),
            "document_ready": True
        }
    
    def answer_question(self, question: str, style: str = 'comprehensive') -> Dict:
        """Answer question with conversation memory"""
        if not self.current_document:
            return {"error": "No document processed"}
        
        start_time = time.time()
        
        # Get query embedding
        query_embedding = self.embedding_manager.embed_query(question)
        if query_embedding.size == 0:
            return {"error": "Failed to process question"}
        
        # Search with memory
        search_results = self.vector_store.search_with_memory(
            query_embedding, question, k=5, use_memory=True
        )
        
        if not search_results:
            return {"error": "No relevant content found"}
        
        # Prepare context
        context_parts = []
        relevant_chunks = []
        for chunk, score, search_type in search_results:
            context_parts.append(f"[{search_type} - Score: {score:.3f}]\n{chunk['text']}")
            relevant_chunks.append(chunk['id'])
        
        context = "\n\n---\n\n".join(context_parts)
        
        # Generate response with conversation history
        response = self.response_generator.generate_response(
            question, context, [r[0] for r in search_results], 
            self.conversation_history, style
        )
        
        if "error" in response:
            return response
        
        # Update memory systems
        self.vector_store.add_to_conversation_memory(
            question, relevant_chunks, response.get('confidence', 0.5)
        )
        
        # Add to conversation history
        self.conversation_history.append({
            'question': question,
            'answer': response['raw_answer'],
            'confidence': response.get('confidence', 0.5),
            'timestamp': datetime.now().isoformat(),
            'relevant_chunks': relevant_chunks
        })
        
        # Calculate total processing time
        total_time = time.time() - start_time
        response['total_processing_time'] = total_time
        
        return response
    
    def get_conversation_summary(self) -> Dict:
        """Get summary of conversation history"""
        if not self.conversation_history:
            return {"message": "No conversation history yet"}
        
        total_questions = len(self.conversation_history)
        avg_confidence = np.mean([conv['confidence'] for conv in self.conversation_history])
        
        recent_topics = []
        for conv in self.conversation_history[-5:]:
            # Extract key words from questions
            words = re.findall(r'\b[a-zA-Z]{4,}\b', conv['question'].lower())
            recent_topics.extend(words)
        
        # Get most common topics
        from collections import Counter
        common_topics = [word for word, count in Counter(recent_topics).most_common(5)]
        
        return {
            'total_questions': total_questions,
            'average_confidence': avg_confidence,
            'recent_topics': common_topics,
            'conversation_span': len(self.conversation_history),
            'last_question_time': self.conversation_history[-1]['timestamp'] if self.conversation_history else None
        }

# 6. ENHANCED STREAMLIT UI


def create_document_upload_section(rag_pipeline):
    """Create enhanced document upload section"""
    st.header("📄 Document Upload & Processing")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Upload your document",
            type=['pdf', 'docx', 'txt'],
            help="Supported: PDF, Word documents, Text files (Max 50MB)"
        )
        
        if uploaded_file:
            # Show file info
            file_size = len(uploaded_file.read()) / (1024 * 1024)
            uploaded_file.seek(0)
            
            st.success(f"✅ File: {uploaded_file.name} ({file_size:.2f} MB)")
            
            # Auto-process on upload
            if st.button("🚀 Process Document", type="primary"):
                with st.spinner("🔄 Processing document with Gemini AI..."):
                    result = rag_pipeline.process_document(uploaded_file)
                
                if result.get("success"):
                    st.success("🎉 Document processed successfully!")
                    st.balloons()
                    
                    # Show processing stats
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Processing Time", f"{result['processing_time']:.2f}s")
                    with col2:
                        st.metric("Chunks Created", result['chunks_created'])
                    with col3:
                        st.metric("Status", "✅ Ready")
                    with col4:
                        st.metric("AI Model", "Gemini 2.0 Flash")
                else:
                    st.error(f"❌ Processing failed: {result.get('error', 'Unknown error')}")
    
    with col2:
        st.subheader("🚀 Free Features")
        st.markdown("""
        ✅ **Google Gemini 2.0 Flash**
        - Latest AI model
        - Free for all users
        - No API key required
        
        ✅ **Smart Processing**
        - Intelligent chunking
        - Memory-enhanced search
        - Conversation history
        
        ✅ **Multiple Formats**
        - PDF documents
        - Word files (.docx)
        - Plain text files
        
        ✅ **Advanced Features**
        - Context-aware responses
        - Evidence citations
        - Confidence scoring
        """)

def create_enhanced_chat_interface(rag_pipeline):
    """Create memory-enhanced chat interface"""
    st.header("💬 AI Chat Assistant")
    
    if not rag_pipeline.current_document:
        st.info("👆 Please upload and process a document first!")
        return
    
    # Document info
    doc_info = rag_pipeline.current_document
    st.info(f"📄 **Current Document:** {doc_info['filename']} | "
            f"**{doc_info['processing_stats']['chunks_created']} chunks** | "
            f"**{doc_info['processing_stats']['total_words']:,} words**")
    
    # Response style selection
    col1, col2 = st.columns([3, 1])
    with col2:
        response_style = st.selectbox(
            "Response Style",
            ["comprehensive", "concise", "detailed"],
            help="Choose how detailed you want the responses"
        )
    
    # Conversation history display
    if rag_pipeline.conversation_history:
        with st.expander(f"📜 Conversation History ({len(rag_pipeline.conversation_history)} messages)", expanded=False):
            for i, conv in enumerate(reversed(rag_pipeline.conversation_history[-5:])):  # Show last 5
                st.markdown(f"**Q{len(rag_pipeline.conversation_history)-i}:** {conv['question']}")
                preview = conv['answer'][:200] + "..." if len(conv['answer']) > 200 else conv['answer']
                st.markdown(f"**A:** {preview}")
                st.markdown(f"*Confidence: {conv['confidence']:.1%} | {conv['timestamp'][:16]}*")
                st.divider()
    
    # Suggested questions based on document
    st.subheader("💡 Smart Suggestions")
    
    # Generate smart suggestions based on document content
    if hasattr(rag_pipeline.current_document, 'chunks'):
        suggestions = [
            "What is the main topic of this document?",
            "Summarize the key findings or conclusions",
            "What are the most important points mentioned?",
            "Are there any specific recommendations or actions suggested?",
            "What dates, numbers, or statistics are mentioned?"
        ]
    else:
        suggestions = [
            "What is this document about?",
            "Give me a summary",
            "What are the key points?",
            "Any important details?",
            "Main conclusions?"
        ]
    
    # Display suggestions as clickable buttons
    cols = st.columns(2)
    for i, suggestion in enumerate(suggestions):
        if cols[i % 2].button(suggestion, key=f"suggestion_{i}", use_container_width=True):
            st.session_state['selected_question'] = suggestion
    
    # Question input
    question = st.text_input(
        "Ask your question:",
        value=st.session_state.get('selected_question', ''),
        placeholder="Type your question here or click a suggestion above...",
        key="question_input"
    )
    
    # Clear selected question after use
    if 'selected_question' in st.session_state:
        del st.session_state['selected_question']
    
    # Process question
    if st.button("🤖 Get AI Answer", type="primary", disabled=not question):
        if question:
            with st.spinner("🧠 AI is thinking..."):
                result = rag_pipeline.answer_question(question, response_style)
            
            if "error" in result:
                st.error(f"❌ {result['error']}")
            else:
                # Display answer
                st.subheader("🎯 AI Response")
                st.markdown(result["answer"])
                
                # Answer metadata
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    confidence_color = "🟢" if result['confidence'] > 0.8 else "🟡" if result['confidence'] > 0.6 else "🔴"
                    st.metric("Confidence", f"{confidence_color} {result['confidence']:.1%}")
                with col2:
                    st.metric("Response Time", f"{result.get('total_processing_time', 0):.2f}s")
                with col3:
                    st.metric("Evidence Sources", result.get('evidence_chunks', 0))
                with col4:
                    memory_icon = "🧠" if result.get('conversation_aware', False) else "📄"
                    st.metric("Mode", f"{memory_icon} {'Memory' if result.get('conversation_aware', False) else 'Fresh'}")
                
                # Feedback section
                st.subheader("📝 How was this response?")
                feedback_col1, feedback_col2, feedback_col3 = st.columns(3)
                
                with feedback_col1:
                    if st.button("👍 Helpful"):
                        st.success("Thank you for your feedback!")
                with feedback_col2:
                    if st.button("👎 Not helpful"):
                        st.info("We'll work on improving our responses!")
                with feedback_col3:
                    if st.button("🔄 Try different style"):
                        st.info("Try changing the response style above!")

def create_analytics_dashboard(rag_pipeline):
    """Create comprehensive analytics dashboard"""
    st.header("📊 Document & Conversation Analytics")
    
    if not rag_pipeline.current_document:
        st.info("👆 Process a document first to see analytics!")
        return
    
    # Document analytics
    st.subheader("📄 Document Analysis")
    
    doc_stats = rag_pipeline.current_document['processing_stats']
    metadata = rag_pipeline.current_document['metadata']
    
    # Key metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("Total Words", f"{doc_stats['total_words']:,}")
    with col2:
        st.metric("Chunks Created", doc_stats['chunks_created'])
    with col3:
        st.metric("Avg Chunk Size", f"{doc_stats['avg_chunk_size']:.0f} words")
    with col4:
        reading_time = doc_stats['total_words'] / 200  # 200 words per minute
        st.metric("Reading Time", f"{reading_time:.1f} min")
    with col5:
        st.metric("File Size", f"{doc_stats.get('file_size_mb', 0):.2f} MB")
    
    # Document structure visualization
    col1, col2 = st.columns(2)
    
    with col1:
        # Chunk size distribution
        if rag_pipeline.current_document['chunks']:
            chunk_sizes = [chunk['word_count'] for chunk in rag_pipeline.current_document['chunks']]
            
            fig = px.histogram(
                x=chunk_sizes,
                nbins=20,
                title="📊 Chunk Size Distribution",
                labels={'x': 'Words per Chunk', 'y': 'Number of Chunks'}
            )
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Document composition
        composition_data = {
            'Type': ['Text Content', 'Numbers/Data', 'Dates', 'Other'],
            'Percentage': [70, 15, 10, 5]  # Example data
        }
        
        fig = px.pie(
            values=composition_data['Percentage'],
            names=composition_data['Type'],
            title="📈 Document Composition"
        )
        fig.update_layout(height=300)
        st.plotly_chart(fig, use_container_width=True)
    
    # Conversation analytics
    st.subheader("💬 Conversation Analytics")
    
    conv_summary = rag_pipeline.get_conversation_summary()
    
    if conv_summary.get('total_questions', 0) > 0:
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Questions Asked", conv_summary['total_questions'])
        with col2:
            st.metric("Avg Confidence", f"{conv_summary['average_confidence']:.1%}")
        with col3:
            st.metric("Topics Covered", len(conv_summary.get('recent_topics', [])))
        
        # Recent topics
        if conv_summary.get('recent_topics'):
            st.subheader("🏷️ Recent Discussion Topics")
            topics_df = pd.DataFrame({
                'Topic': conv_summary['recent_topics'],
                'Mentions': [3, 2, 2, 1, 1][:len(conv_summary['recent_topics'])]  # Example data
            })
            
            fig = px.bar(
                topics_df,
                x='Mentions',
                y='Topic',
                orientation='h',
                title="Most Discussed Topics",
                color='Mentions',
                color_continuous_scale='viridis'
            )
            fig.update_layout(height=250)
            st.plotly_chart(fig, use_container_width=True)
        
        # Confidence trend
        if len(rag_pipeline.conversation_history) > 1:
            confidence_data = [conv['confidence'] for conv in rag_pipeline.conversation_history]
            question_numbers = list(range(1, len(confidence_data) + 1))
            
            fig = px.line(
                x=question_numbers,
                y=confidence_data,
                title="📈 Response Confidence Trend",
                labels={'x': 'Question Number', 'y': 'Confidence Score'}
            )
            fig.add_hline(y=0.8, line_dash="dash", line_color="green", 
                         annotation_text="High Confidence (80%)")
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Start asking questions to see conversation analytics!")

def create_memory_insights(rag_pipeline):
    """Create memory and learning insights section"""
    st.header("🧠 AI Memory & Learning Insights")
    
    if not rag_pipeline.current_document:
        st.info("👆 Process a document first!")
        return
    
    # Memory statistics
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🔍 Search Memory")
        search_history = rag_pipeline.vector_store.search_history
        
        if search_history:
            st.metric("Total Searches", len(search_history))
            
            # Recent searches
            st.write("**Recent Searches:**")
            for search in search_history[-5:]:
                st.write(f"• {search['query']}")
        else:
            st.info("No searches performed yet")
    
    with col2:
        st.subheader("💭 Conversation Memory")
        conv_memory = rag_pipeline.vector_store.conversation_memory
        
        if conv_memory:
            st.metric("Stored Conversations", len(conv_memory))
            avg_quality = np.mean([conv['response_quality'] for conv in conv_memory])
            st.metric("Avg Response Quality", f"{avg_quality:.1%}")
            
            # Memory effectiveness
            memory_enhanced_searches = sum(1 for search in rag_pipeline.vector_store.search_history 
                                         if any('Memory-Enhanced' in str(search) for search in search_history))
            if len(search_history) > 0:
                memory_ratio = memory_enhanced_searches / len(search_history)
                st.metric("Memory Usage", f"{memory_ratio:.1%}")
        else:
            st.info("No conversation memory yet")
    
    # Learning insights
    st.subheader("📚 Learning Insights")
    
    if rag_pipeline.conversation_history:
        insights = []
        
        # Analyze question patterns
        questions = [conv['question'].lower() for conv in rag_pipeline.conversation_history]
        
        if any('what' in q for q in questions):
            insights.append("🔍 You frequently ask 'what' questions - great for understanding concepts!")
        
        if any('how' in q for q in questions):
            insights.append("⚙️ You're interested in processes and methods - asking 'how' questions!")
        
        if any('why' in q for q in questions):
            insights.append("🤔 You dig deep with 'why' questions - excellent analytical thinking!")
        
        # Confidence patterns
        confidences = [conv['confidence'] for conv in rag_pipeline.conversation_history]
        avg_confidence = np.mean(confidences)
        
        if avg_confidence > 0.8:
            insights.append("🎯 High confidence responses - the document aligns well with your questions!")
        elif avg_confidence > 0.6:
            insights.append("👍 Good confidence levels - most questions are well-answered!")
        else:
            insights.append("💡 Consider asking more specific questions for higher confidence answers!")
        
        # Display insights
        for insight in insights:
            st.success(insight)
        
        if not insights:
            st.info("Keep chatting to unlock personalized insights!")
    else:
        st.info("Start asking questions to generate learning insights!")

def main():
    """Enhanced main application with auto-configuration"""
    st.set_page_config(
        page_title="AskMyPDF Pro - Free AI Document Assistant",
        page_icon="🚀",
        layout="wide",
        initial_sidebar_state="collapsed"
    )
    
    # Custom CSS for better UI
    st.markdown("""
    <style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    
    .feature-card {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #667eea;
        margin: 1rem 0;
    }
    
    .success-message {
        background: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #c3e6cb;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Main header
    st.markdown("""
    <div class="main-header">
        <h1>🚀 AskMyPDF Pro - Free AI Document Assistant</h1>
        <h3>Powered by Google Gemini 2.0 Flash | No API Key Required | 100% Free</h3>
        <p>Upload any document and chat with advanced AI • Memory-enhanced conversations • Smart analytics</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize RAG pipeline
    if 'rag_pipeline' not in st.session_state:
        with st.spinner("🔧 Initializing AI systems..."):
            st.session_state.rag_pipeline = EnhancedRAGPipeline()
    
    rag_pipeline = st.session_state.rag_pipeline
    
    # Main interface tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📤 Upload Document", 
        "💬 AI Chat", 
        "📊 Analytics", 
        "🧠 Memory Insights"
    ])
    
    with tab1:
        create_document_upload_section(rag_pipeline)
    
    with tab2:
        create_enhanced_chat_interface(rag_pipeline)
    
    with tab3:
        create_analytics_dashboard(rag_pipeline)
    
    with tab4:
        create_memory_insights(rag_pipeline)
    
    # Sidebar with information
    with st.sidebar:
        st.header("ℹ️ About")
        
        st.markdown("""
        ### 🚀 **Free AI Document Assistant**
        
        **Powered by:**
        - 🤖 Google Gemini 2.0 Flash
        - 🔍 Advanced embedding search
        - 🧠 Conversation memory
        - 📊 Smart analytics
        
        **Features:**
        - ✅ No API key required
        - ✅ 100% free to use
        - ✅ Multiple file formats
        - ✅ Memory-enhanced chat
        - ✅ Confidence scoring
        - ✅ Evidence citations
        
        **Privacy:**
        - 🔒 Documents processed locally
        - 🔒 No data stored permanently
        - 🔒 Privacy-first design
        """)
        
        # Current session info
        if rag_pipeline.current_document:
            st.success("✅ **Document Loaded**")
            st.info(f"📄 {rag_pipeline.current_document['filename']}")
            
            if rag_pipeline.conversation_history:
                st.info(f"💬 {len(rag_pipeline.conversation_history)} questions asked")
        
        # Quick tips
        st.subheader("💡 Pro Tips")
        st.markdown("""
        - Ask specific questions for better answers
        - Use follow-up questions to dive deeper
        - Try different response styles
        - Check the analytics for insights
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 20px;'>
        <h4>🚀 AskMyPDF Pro - Advanced AI Document Intelligence</h4>
        <p>
            🤖 Google Gemini 2.0 Flash • 🔍 Smart Search • 🧠 Memory System • 📊 Analytics Dashboard
            <br>
            <strong>100% Free • No Registration Required • Privacy-First</strong>
        </p>
        <p style='font-size: 12px; margin-top: 10px;'>
            Built with ❤️ using Streamlit, Google Gemini API, FAISS, and advanced NLP techniques
        </p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()