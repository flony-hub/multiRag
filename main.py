# -*- coding: utf-8 -*-
"""
Created on Mon Mar 23 16:48:59 2026

@author: tissera
"""

# -*- coding: utf-8 -*-
"""
Multi-Agent RAG System - Versión para Archivos Grandes
Soporte para archivos PDF de gran tamaño con procesamiento por partes
"""

import re
import os
import json
from typing import List, Dict, Any
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import tempfile
import time
from datetime import datetime
import PyPDF2
from pathlib import Path

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    st.error("❌ No se encontró GROQ_API_KEY en el archivo .env")
    st.stop()

# Configuración de página
st.set_page_config(page_title="Multi-Agent RAG System", layout="wide")
st.title("🤖 Multi-Agent RAG System")
st.markdown("Sistema con múltiples agentes especializados - Soporte para archivos grandes")

# Inicializar session state
if "short_term_memory" not in st.session_state:
    st.session_state.short_term_memory = []
if "long_term_memory" not in st.session_state:
    st.session_state.long_term_memory = {}
if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []
if "vector_store_ready" not in st.session_state:
    st.session_state.vector_store_ready = False
if "processing_status" not in st.session_state:
    st.session_state.processing_status = {}

# Sidebar
with st.sidebar:
    st.header("📁 Configuración")
    
    # Configuración de chunking para archivos grandes
    st.subheader("⚙️ Configuración de Procesamiento")
    chunk_size = st.slider("Tamaño de fragmento (chunk)", 200, 2000, 500, help="Fragmentos más pequeños = más precisión, fragmentos más grandes = más contexto")
    chunk_overlap = st.slider("Superposición entre fragmentos", 0, 200, 50, help="Ayuda a mantener contexto entre fragmentos")
    
    # Subida de archivos con límite aumentado
    st.subheader("📄 Documentos")
    uploaded_files = st.file_uploader(
        "Sube tus archivos (PDF, TXT, CSV)", 
        accept_multiple_files=True,
        type=['pdf', 'txt', 'csv'],
        help="Soporta archivos de hasta 500MB (se procesan por partes)"
    )
    
    # Mostrar tamaño total de archivos
    if uploaded_files:
        total_size = sum(f.size for f in uploaded_files) / (1024 * 1024)
        st.info(f"📊 Tamaño total: {total_size:.2f} MB")
        
        if total_size > 200:
            st.warning("⚠️ Archivos grandes detectados. El procesamiento tomará varios minutos.")
    
    # Botón para procesar
    if uploaded_files and st.button("🚀 Procesar Documentos", type="primary"):
        st.session_state.vector_store_ready = False
        st.rerun()
    
    st.success("✅ API Key configurada")
    
    with st.expander("🤖 Arquitectura Multi-Agent"):
        st.markdown("""
        **Agentes Especializados:**
        1. **Planner Agent** - Descompone consultas complejas
        2. **Retriever Agent** - Búsqueda multi-fuente
        3. **Reasoning Agent** - Razonamiento (CoT, ReACT)
        4. **Aggregator Agent** - Síntesis de respuestas
        
        **Procesamiento de archivos grandes:**
        - 📦 División automática por páginas
        - ⚡ Procesamiento en lotes
        - 💾 Memoria optimizada
        - 🔄 Barra de progreso en tiempo real
        """)

def limpieza(text):
    """Limpia el texto de caracteres no deseados"""
    if not text:
        return ""
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'Page \d+', '', text)
    text = re.sub(r'[^\w\s\.\,\!\?]', '', text)
    return text.strip()

def format_docs(docs):
    """Formatea documentos para el contexto"""
    if not docs:
        return "No hay información disponible."
    return "\n\n".join([doc.page_content[:500] for doc in docs])

def process_large_pdf(file_path, chunk_size=500, chunk_overlap=50, progress_callback=None):
    """
    Procesa PDFs grandes página por página para evitar problemas de memoria
    """
    all_documents = []
    total_pages = 0
    
    try:
        # Obtener número total de páginas
        with open(file_path, 'rb') as f:
            pdf_reader = PyPDF2.PdfReader(f)
            total_pages = len(pdf_reader.pages)
        
        # Procesar páginas en lotes
        batch_size = 10  # Procesar 10 páginas por lote
        for batch_start in range(0, total_pages, batch_size):
            batch_end = min(batch_start + batch_size, total_pages)
            
            # Crear un loader temporal para este lote
            loader = PyPDFLoader(file_path)
            docs = loader.load()
            
            # Seleccionar solo las páginas del lote actual
            batch_docs = [doc for i, doc in enumerate(docs) if batch_start <= i < batch_end]
            all_documents.extend(batch_docs)
            
            # Actualizar progreso
            if progress_callback:
                progress_callback((batch_end / total_pages) * 100)
        
        return all_documents
    except Exception as e:
        st.error(f"Error procesando PDF: {e}")
        return []

def process_large_file(file_path, file_type, chunk_size=500, chunk_overlap=50, progress_callback=None):
    """
    Procesa archivos grandes según su tipo
    """
    if file_type == 'pdf':
        return process_large_pdf(file_path, chunk_size, chunk_overlap, progress_callback)
    else:
        # Para TXT y CSV, usar loader normal
        if file_type == 'txt':
            loader = TextLoader(file_path, encoding='utf-8')
        elif file_type == 'csv':
            loader = CSVLoader(file_path)
        else:
            return []
        
        docs = loader.load()
        if progress_callback:
            progress_callback(100)
        return docs

# ==================== AGENTES ESPECIALIZADOS ====================

class PlannerAgent:
    """Agente Planificador"""
    def __init__(self, llm):
        self.llm = llm
    
    def plan(self, query: str, history: List) -> Dict:
        prompt = ChatPromptTemplate.from_template("""
        Eres un Agente Planificador. Analiza la consulta del usuario y crea un plan.
        
        Consulta: {query}
        Historial: {history}
        
        Genera un plan JSON:
        {{
            "query_type": "factual|analítica|comparativa|compleja",
            "sub_queries": ["subquery1", "subquery2"],
            "search_strategy": "semantic|keyword|hybrid",
            "keywords": ["keyword1", "keyword2"]
        }}
        """)
        
        try:
            chain = prompt | self.llm | StrOutputParser()
            result = chain.invoke({"query": query, "history": str(history[-3:]) if history else "Sin historial"})
            return json.loads(result)
        except:
            return {"query_type": "factual", "sub_queries": [query], "search_strategy": "semantic", "keywords": []}

class RetrieverAgent:
    """Agente Recuperador"""
    def __init__(self, vector_store):
        self.vector_store = vector_store
        self.retriever = vector_store.as_retriever(search_type="mmr", search_kwargs={"k": 5})
    
    def retrieve(self, query: str, strategy: str = "semantic") -> List:
        try:
            return self.retriever.invoke(query)
        except:
            return []

class ReasoningAgent:
    """Agente Razonador"""
    def __init__(self, llm):
        self.llm = llm
    
    def reason_with_cot(self, query: str, context: str) -> str:
        if not context or context == "No hay información disponible.":
            return "No hay suficiente información para realizar razonamiento."
        
        prompt = ChatPromptTemplate.from_template("""
        Realiza razonamiento paso a paso (Chain of Thought):
        
        Contexto: {context}
        Consulta: {query}
        
        Razonamiento paso a paso:
        """)
        
        try:
            chain = prompt | self.llm | StrOutputParser()
            return chain.invoke({"context": context, "query": query})
        except:
            return "Error en el razonamiento."

class AggregatorAgent:
    """Agente Agregador"""
    def __init__(self, llm):
        self.llm = llm
    
    def aggregate(self, query: str, responses: List[Dict]) -> str:
        if not responses:
            return "No se encontró información relevante."
        
        prompt = ChatPromptTemplate.from_template("""
        Sintetiza las siguientes respuestas en una respuesta coherente:
        
        Consulta: {query}
        Respuestas: {responses}
        
        Respuesta sintetizada:
        """)
        
        formatted_responses = "\n\n".join([f"Agente {r['agent']}: {r['response'][:500]}" for r in responses])
        
        try:
            chain = prompt | self.llm | StrOutputParser()
            return chain.invoke({"query": query, "responses": formatted_responses})
        except:
            return responses[0]['response'] if responses else "Error al sintetizar."

# ==================== PROCESAMIENTO DE DOCUMENTOS ====================

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if uploaded_files and not st.session_state.vector_store_ready:
    all_documents = []
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    total_files = len(uploaded_files)
    
    for file_idx, uploaded_file in enumerate(uploaded_files):
        file_size_mb = uploaded_file.size / (1024 * 1024)
        status_text.info(f"📄 Procesando archivo {file_idx + 1}/{total_files}: {uploaded_file.name} ({file_size_mb:.1f} MB)")
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{uploaded_file.name}") as tmp_file:
            # Escribir en partes para archivos grandes
            chunk_size_bytes = 1024 * 1024  # 1MB chunks
            for chunk in iter(lambda: uploaded_file.read(chunk_size_bytes), b''):
                tmp_file.write(chunk)
            tmp_path = tmp_file.name
        
        # Determinar tipo de archivo
        file_type = uploaded_file.name.split('.')[-1].lower()
        
        # Procesar según tipo
        try:
            docs = []
            
            if file_type == 'pdf':
                # Procesar PDF página por página
                with st.spinner(f"📖 Leyendo PDF: {uploaded_file.name}"):
                    pdf_progress = st.empty()
                    
                    def update_progress(percent):
                        pdf_progress.progress(percent / 100, text=f"Leyendo páginas... {percent:.0f}%")
                    
                    docs = process_large_pdf(tmp_path, chunk_size, chunk_overlap, update_progress)
                    pdf_progress.empty()
            
            elif file_type == 'txt':
                # Procesar TXT grande por líneas
                with open(tmp_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                from langchain_core.documents import Document
                docs = [Document(page_content=content, metadata={"source": uploaded_file.name})]
            
            elif file_type == 'csv':
                # Procesar CSV
                loader = CSVLoader(tmp_path)
                docs = loader.load()
            
            if docs:
                all_documents.extend(docs)
                st.success(f"✅ {uploaded_file.name}: {len(docs)} páginas/fragmentos")
            else:
                st.warning(f"⚠️ {uploaded_file.name}: No se pudo extraer texto")
                
        except Exception as e:
            st.error(f"Error en {uploaded_file.name}: {str(e)}")
        
        # Actualizar progreso general
        progress_bar.progress((file_idx + 1) / total_files)
    
    status_text.empty()
    progress_bar.empty()
    
    if not all_documents:
        st.error("❌ No se pudo procesar ningún documento")
        st.stop()
    
    # Limpieza de texto
    with st.spinner("🧹 Limpiando texto..."):
        for doc in all_documents:
            if doc.page_content:
                doc.page_content = limpieza(doc.page_content)
        
        # Filtrar documentos vacíos
        all_documents = [doc for doc in all_documents if doc.page_content and len(doc.page_content) > 50]
    
    if not all_documents:
        st.error("❌ Después de limpiar, no quedó texto válido")
        st.stop()
    
    # Chunking
    with st.spinner("✂️ Dividiendo en fragmentos..."):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, 
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ".", " ", ""]
        )
        chunks = splitter.split_documents(all_documents)
    
    if not chunks:
        st.error("❌ No se pudieron crear fragmentos")
        st.stop()
    
    st.success(f"✅ Procesado: {len(all_documents)} documentos → {len(chunks)} fragmentos")
    
    # Embeddings
    with st.spinner("🔢 Creando embeddings (puede tomar varios minutos)..."):
        try:
            os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
            
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
            
            # Crear vector store con progreso
            batch_size = 100
            vector_store = None
            
            for i in range(0, len(chunks), batch_size):
                batch = chunks[i:i+batch_size]
                if vector_store is None:
                    vector_store = FAISS.from_documents(batch, embeddings)
                else:
                    vector_store.add_documents(batch)
                
                # Mostrar progreso
                progress = min(100, int((i + batch_size) / len(chunks) * 100))
                st.progress(progress / 100, text=f"Creando embeddings... {progress}%")
            
            st.session_state.vector_store = vector_store
            st.session_state.vector_store_ready = True
            st.success("✅ Base de conocimientos creada exitosamente!")
            
        except Exception as e:
            st.error(f"❌ Error al crear embeddings: {str(e)}")
            st.stop()

# ==================== INTERFAZ DE CHAT ====================

if st.session_state.vector_store_ready and st.session_state.vector_store:
    
    # Mostrar historial
    for message in st.session_state.conversation_history[-10:]:
        if message["role"] == "user":
            st.chat_message("user").write(message["content"])
        else:
            with st.chat_message("assistant"):
                st.write(message["content"])
    
    # Input
    user_query = st.chat_input("Hazle una pregunta a tus documentos...")
    
    if user_query:
        st.session_state.conversation_history.append({
            "role": "user",
            "content": user_query,
            "timestamp": datetime.now()
        })
        
        st.chat_message("user").write(user_query)
        
        with st.chat_message("assistant"):
            with st.spinner("🤔 Procesando..."):
                
                llm = ChatGroq(model_name="llama-3.3-70b-versatile", temperature=0, groq_api_key=GROQ_API_KEY)
                planner = PlannerAgent(llm)
                retriever_agent = RetrieverAgent(st.session_state.vector_store)
                reasoner = ReasoningAgent(llm)
                aggregator = AggregatorAgent(llm)
                
                # Planificar
                with st.status("📋 Planificando...", expanded=False) as status:
                    plan = planner.plan(user_query, st.session_state.conversation_history)
                    status.update(label=f"Plan: {plan.get('query_type', 'N/A')}")
                
                # Buscar
                with st.status("🔍 Buscando...", expanded=False) as status:
                    responses = []
                    sub_queries = plan.get('sub_queries', [user_query])
                    
                    for i, sub_query in enumerate(sub_queries[:3]):
                        docs = retriever_agent.retrieve(sub_query)
                        if docs:
                            responses.append({
                                "agent": f"Retriever-{i}",
                                "response": format_docs(docs),
                                "docs": docs
                            })
                    status.update(label=f"✅ {len(responses)} fragmentos encontrados")
                
                # Razonar
                with st.status("🧠 Razonando...", expanded=False) as status:
                    combined_context = "\n\n".join([r["response"] for r in responses]) if responses else ""
                    reasoning = reasoner.reason_with_cot(user_query, combined_context)
                    status.update(label="✅ Razonamiento completado")
                
                # Sintetizar
                final_answer = aggregator.aggregate(user_query, responses) if responses else "No se encontró información relevante."
                
                # Mostrar respuesta
                st.write("### 📝 Respuesta:")
                st.write(final_answer)
                
                # Detalles opcionales
                with st.expander("📋 Ver detalles"):
                    st.json(plan)
                    st.text(reasoning[:500] + "...")
                
                # Guardar en memoria
                st.session_state.conversation_history.append({
                    "role": "assistant",
                    "content": final_answer,
                    "timestamp": datetime.now()
                })
else:
    st.info("📂 **Sube documentos para comenzar**")
    st.markdown("""
    ### 📖 Instrucciones:
    
    1. **Sube tus documentos** desde la barra lateral izquierda
       - Soporta archivos grandes (más de 200MB)
       - Formatos: PDF, TXT, CSV
    
    2. **Configura el procesamiento** (opcional)
       - Ajusta el tamaño de fragmentos según tu preferencia
       - Fragmentos más pequeños = más precisión
       - Fragmentos más grandes = más contexto
    
    3. **Haz clic en "Procesar Documentos"**
       - El sistema procesará los archivos página por página
       - Verás el progreso en tiempo real
       - Puede tomar varios minutos para archivos grandes
    
    4. **¡Empieza a preguntar!**
       - El sistema usará múltiples agentes para responder
       - Verás el plan, búsqueda y razonamiento en acción
    """)