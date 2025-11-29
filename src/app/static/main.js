const imageInput = document.getElementById("imageInput");
const uploadBox = document.getElementById("uploadBox");
const preview = document.getElementById("preview");
const resultContent = document.getElementById("resultContent");
const loading = document.getElementById("loading");
const error = document.getElementById("error");

imageInput.addEventListener("change", function (e) {
  const file = e.target.files[0];
  if (file) {
    handleFile(file);
  }
});

uploadBox.addEventListener("dragover", function (e) {
  e.preventDefault();
});

uploadBox.addEventListener("drop", function (e) {
  e.preventDefault();
  const file = e.dataTransfer.files[0];
  if (file && file.type.startsWith("image/")) {
    imageInput.files = e.dataTransfer.files;
    handleFile(file);
  }
});

function handleFile(file) {
  if (!file.type.startsWith("image/")) {
    showError("Vui lòng chọn file ảnh!");
    return;
  }

  if (file.size > 10 * 1024 * 1024) {
    showError("File quá lớn! Vui lòng chọn file nhỏ hơn 10MB.");
    return;
  }

  const reader = new FileReader();
  reader.onload = function (e) {
    preview.innerHTML = `<img src="${e.target.result}" alt="Preview">`;
    preview.classList.remove("hidden");

    predictImage(file);
  };
  reader.readAsDataURL(file);
}

async function predictImage(file) {
  loading.classList.remove("hidden");
  resultContent.innerHTML = "";
  error.classList.add("hidden");

  const formData = new FormData();
  formData.append("image", file);

  try {
    const apiUrl =
      window.location.port === "5500"
        ? "http://localhost:5000/predict"
        : "/predict";

    const response = await fetch(apiUrl, {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      let errorText = "";
      try {
        errorText = await response.text();
        const errorData = JSON.parse(errorText);
        throw new Error(errorData.error || `Server error (${response.status})`);
      } catch (parseErr) {
        throw new Error(
          `Server error (${response.status}): ${
            errorText || response.statusText
          }`
        );
      }
    }

    const contentType = response.headers.get("content-type");
    if (!contentType || !contentType.includes("application/json")) {
      const text = await response.text();
      throw new Error(
        `Invalid response format. Server returned: ${text.substring(0, 100)}`
      );
    }

    let data;
    try {
      const text = await response.text();
      if (!text || text.trim() === "") {
        throw new Error("Empty response from server");
      }
      data = JSON.parse(text);
    } catch (parseError) {
      console.error("JSON parse error:", parseError);
      const text = await response.text();
      console.error("Response text:", text);
      throw new Error(
        `Failed to parse server response. Please check server logs.`
      );
    }

    if (data.success) {
      displayResult(data.result);
    } else {
      showError(data.error || "Có lỗi xảy ra khi xử lý ảnh.");
    }
  } catch (err) {
    console.error("Predict error:", err);
    showError("Lỗi: " + err.message);
  } finally {
    loading.classList.add("hidden");
  }
}

function displayResult(result) {
  let html = '<div class="prediction-result">';

  html += `
        <div class="prediction-main">
            <div class="prediction-header">
                <div class="class-id">${result.class_id}</div>
                <div class="class-info">
                    <div class="class-name">${
                      result.class_name_vi || result.class_name
                    }</div>
                    <div class="class-label">Class ${result.class_id}</div>
                </div>
            </div>
            <div class="confidence">
                <span class="confidence-label">Độ tin cậy:</span>
                <span class="confidence-value">${(
                  result.confidence * 100
                ).toFixed(2)}%</span>
            </div>
        </div>
    `;

  html += `
        <div class="meta-image-container">
            <h3>Ảnh mẫu tham khảo</h3>
            <img src="/meta/${result.class_id}" alt="Reference" class="meta-image" onerror="this.style.display='none'">
        </div>
    `;

  html += "</div>";

  resultContent.innerHTML = html;
}

function showError(message) {
  error.textContent = message;
  error.classList.remove("hidden");
  setTimeout(() => {
    error.classList.add("hidden");
  }, 5000);
}
