# Use an official Python runtime as a parent base image
FROM python:3.10-slim

# Set the working directory inside the container
WORKDIR /app

# Copy the requirements file to install dependencies first (caches this layer)
COPY requirements.txt .

# Install all necessary Python libraries
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the project files into the container
COPY . .

# Expose the port Jupyter runs on
EXPOSE 8888

# Command to launch Jupyter Notebook when the container starts
# We use 'python -m notebook' instead of just 'jupyter notebook' to ensure it's found
CMD ["python", "-m", "notebook", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]