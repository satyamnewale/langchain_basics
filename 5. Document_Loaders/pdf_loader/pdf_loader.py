# pyPDFLoader is used for simple pdf loading, each page has its own text dict in list and can only be used for simple text extraction ,not for complex text extraction from images in pdf document or scanned images doc

# types and usage : 
# simple, clean pdf -> PyPDFLoader
# PDFs with tables/columns -> PDFPlumberLoader
# scanned images -> UnstructuredPDFLoader or AmazonTextractPDFLoader
# need layout and image data -> PyMuPDFLoader
# want best structure extraction -> UnstructuredPDFLoader 

# python.langchain.com/docs/integrations/document_loaders/#pdfs

# similarly loaded as tectLoader but need pyPDF installed