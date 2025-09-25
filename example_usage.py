from vector_store import VectorStore
import time

def main():
    # Initialize the vector store
    print("Initializing vector store...")
    # Use a fresh DB file to avoid conflicts with older schemas
    vector_store = VectorStore(db_path="example_store_v2.db")
    store = vector_store.create_store("Example Store")
    store_id = store["id"]
    
    # Example documents
    documents = [
        """
        Machine learning is a method of data analysis that automates analytical model building. 
        It is a branch of artificial intelligence based on the idea that systems can learn from data, 
        identify patterns and make decisions with minimal human intervention.
        """,
        """
        Deep learning is a subset of machine learning where artificial neural networks, 
        algorithms inspired by the human brain, learn from large amounts of data. 
        Deep learning drives many AI applications that improve automation, performing analytical and physical tasks.
        """,
        """
        Natural Language Processing (NLP) is a field of artificial intelligence that enables 
        computers to understand, interpret, and generate human language. It helps machines 
        read and understand text or speech data.
        """
    ]
    
    # Add documents to the vector store
    print("\nAdding documents to the vector store...")
    for i, doc in enumerate(documents, 1):
        result = vector_store.add_file_to_store(
            store_id=store_id,
            filename=f"document_{i}.txt",
            content=doc,
            chunk_size=200,
            overlap=20,
        )
        print(f"Added document {result['document_id']} with {result['chunks']} chunks")
    
    # Wait a moment for embeddings to be processed
    print("\nProcessing embeddings...")
    time.sleep(2)
    
    # Search for similar content
    queries = [
        "What is AI?",
        "How do neural networks work?",
        "Tell me about language processing"
    ]
    
    for query in queries:
        print(f"\nSearching for: '{query}'")
        results = vector_store.query_store(store_id=store_id, q=query, top_k=2)

        print(f"Top {len(results)} results:")
        for i, result in enumerate(results, 1):
            print(f"\nResult {i} (similarity: {result['similarity']:.4f}):")
            print(f"Document ID: {result['doc_id']}")
            print(f"Filename: {result['filename']}")
            print(f"Chunk #{result['seq']}: {result['text'][:150]}...")
    
    # Example of task description
    print("\n" + "="*80)
    print("TASK DESCRIPTION EXAMPLE")
    print("="*80)
    
    task_queries = [
        "Explain machine learning",
        "What's the difference between AI and ML?",
        "How does NLP work?"
    ]
    
    for query in task_queries:
        print(f"\nDescribing task: '{query}'")
        description = vector_store.describe_task(
            task_title=query,
            task_notes="",
            vector_store_id=store_id,
            top_k=3,
            add_keywords=True,
        )
        print(f"Title: {description['title']}")
        print(f"Summary: {description['summary']}")
        print(f"Keywords: {', '.join(description['keywords']) if description['keywords'] else '(none)'}")
        print(f"Context chunks used: {len(description['context'])}")

if __name__ == "__main__":
    main()

