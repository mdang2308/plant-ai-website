/*
 * NÔNG TRÍ AI - Frontend / Backend integration
 * API backend: http://127.0.0.1:8000
 *
 * Disease: POST /api/disease/analyze
 * Pest:    POST /api/pest/analyze
 *
 * FormData:
 *   file      -> image file (required)
 *   symptoms  -> Vietnamese symptom text (optional)
 */

(() => {
    "use strict";

    const API_BASE_URL = window.location.origin;

    const imageInput = document.getElementById("image-input");
    const uploadArea = document.getElementById("upload-area");
    const uploadPlaceholder = document.getElementById("upload-placeholder");
    const previewContainer = document.getElementById("preview-container");
    const imagePreview = document.getElementById("image-preview");
    const removeImageButton = document.getElementById("remove-image");
    const analyzeButton = document.getElementById("analyze-button");
    const statusMessage = document.getElementById("status-message");
    const symptomsInput = document.getElementById("symptoms");
    const resultSection = document.getElementById("result-section");
    const resultContent = document.getElementById("result-content");

    if (!imageInput || !uploadArea || !analyzeButton) {
        console.warn("Nông Trí AI: Không tìm thấy các thành phần upload/phân tích trên trang.");
        return;
    }

    const mode = document.body.dataset.mode;
    const endpointByMode = {
        disease: "/api/disease/analyze",
        pest: "/api/pest/analyze"
    };

    if (!endpointByMode[mode]) {
        console.warn("Nông Trí AI: data-mode phải là 'disease' hoặc 'pest'.");
        return;
    }

    let selectedImage = null;
    let previewUrl = null;

    function showStatus(message, isError = false) {
        if (!statusMessage) return;
        statusMessage.textContent = message;
        statusMessage.classList.remove("hidden", "error");
        if (isError) statusMessage.classList.add("error");
    }

    function clearStatus() {
        if (!statusMessage) return;
        statusMessage.textContent = "";
        statusMessage.classList.add("hidden");
        statusMessage.classList.remove("error");
    }

    function setLoading(isLoading) {
        analyzeButton.disabled = isLoading;
        analyzeButton.innerHTML = isLoading
            ? "Đang phân tích bằng AI..."
            : 'Bắt đầu phân tích <span>→</span>';
    }

    function clearPreviousResult() {
        if (resultSection) resultSection.classList.add("hidden");
        if (resultContent) resultContent.replaceChildren();
    }

    function displayImage(file) {
        if (!file) return;

        if (!file.type || !file.type.startsWith("image/")) {
            showStatus("Vui lòng chọn một tệp hình ảnh hợp lệ.", true);
            return;
        }

        if (file.size > 10 * 1024 * 1024) {
            showStatus("Ảnh vượt quá 10MB. Vui lòng chọn ảnh khác.", true);
            return;
        }

        selectedImage = file;

        if (previewUrl) URL.revokeObjectURL(previewUrl);
        previewUrl = URL.createObjectURL(file);

        if (imagePreview) imagePreview.src = previewUrl;
        if (uploadPlaceholder) uploadPlaceholder.classList.add("hidden");
        if (previewContainer) previewContainer.classList.remove("hidden");

        clearStatus();
        clearPreviousResult();
    }

    function removeImage(event) {
        if (event) {
            event.preventDefault();
            event.stopPropagation();
        }

        selectedImage = null;
        imageInput.value = "";

        if (previewUrl) {
            URL.revokeObjectURL(previewUrl);
            previewUrl = null;
        }

        if (imagePreview) imagePreview.removeAttribute("src");
        if (previewContainer) previewContainer.classList.add("hidden");
        if (uploadPlaceholder) uploadPlaceholder.classList.remove("hidden");

        clearStatus();
        clearPreviousResult();
    }

    imageInput.addEventListener("change", event => {
        displayImage(event.target.files && event.target.files[0]);
    });

    if (removeImageButton) {
        removeImageButton.addEventListener("click", removeImage);
    }

    uploadArea.addEventListener("dragover", event => {
        event.preventDefault();
        uploadArea.classList.add("dragover");
    });

    uploadArea.addEventListener("dragleave", () => {
        uploadArea.classList.remove("dragover");
    });

    uploadArea.addEventListener("drop", event => {
        event.preventDefault();
        uploadArea.classList.remove("dragover");
        const file = event.dataTransfer && event.dataTransfer.files[0];
        if (file) {
            displayImage(file);
            try {
                const transfer = new DataTransfer();
                transfer.items.add(file);
                imageInput.files = transfer.files;
            } catch (_) {
                // Preview vẫn hoạt động; selectedImage được dùng để gửi API.
            }
        }
    });

    function makeElement(tag, className, text) {
        const element = document.createElement(tag);
        if (className) element.className = className;
        if (text !== undefined && text !== null) {
            element.textContent = String(text);
        }
        return element;
    }

    // Chuẩn hóa cách viết: ký tự đầu tiên của mọi nội dung hiển thị được viết hoa.
    function capitalizeFirst(value) {
        const text = String(value ?? "");
        const first = Array.from(text.trimStart())[0];
        if (!first) return text;
        const index = text.indexOf(first);
        return text.slice(0, index) + first.toLocaleUpperCase("vi-VN") + text.slice(index + first.length);
    }

    function addText(parent, tag, className, text) {
        const element = makeElement(tag, className, text == null ? text : capitalizeFirst(text));
        parent.appendChild(element);
        return element;
    }

    function formatPercent(item) {
        if (!item) return "—";
        const raw = item.percentage ?? (item.probability != null ? Number(item.probability) * 100 : null);
        const value = Number(raw);
        return Number.isFinite(value) ? `${value.toFixed(2)}%` : "—";
    }

    function injectResultStyles() {
        if (document.getElementById("ai-result-layout-styles")) return;
        const style = document.createElement("style");
        style.id = "ai-result-layout-styles";
        style.textContent = `
          #result-content{display:grid;gap:22px;color:#203528}
          .ai-result-heading{margin:4px 0 2px;padding:4px 2px 10px}
          .ai-result-heading .eyebrow{display:inline-flex;color:#244C3B;background:#E5EDE2;border:1px solid #C9D8C7;border-radius:999px;padding:7px 12px;font-size:12px;font-weight:850;letter-spacing:.07em}
          .ai-result-heading h2{font-size:clamp(25px,3vw,35px);margin:12px 0 0;color:#244C3B;font-weight:850}
          .ai-final-result{background:#244C3B;border:1px solid #789B78;border-radius:18px;padding:26px;display:grid;gap:11px;box-shadow:0 8px 24px rgba(36,76,59,.12)}
          .ai-result-eyebrow{display:inline-flex;width:max-content;color:#E3EEE5;background:rgba(169,200,177,.16);border:1px solid rgba(169,200,177,.42);border-radius:999px;padding:7px 12px;font-size:15px;font-weight:850;letter-spacing:.07em}
          .ai-final-name{font-size:clamp(24px,3vw,34px);line-height:1.25;margin:2px 0;color:#fff;font-weight:850}
          .ai-final-meta{color:#E5EDE2;margin:0}
          .ai-final-score-label{color:#A9C8B1;font-weight:800;margin:7px 0 0}
          .ai-final-score{font-size:36px;font-weight:900;color:#A9C8B1;line-height:1.1;margin:0}
          .ai-result-grid{display:grid;grid-template-columns:1fr;gap:14px}
          .ai-mini-card,.ai-result-card{background:#fff;border:1px solid #DCE5DC;border-radius:15px;padding:19px;min-width:0;box-shadow:0 4px 15px rgba(36,76,59,.05)}
          .ai-mini-title,.ai-result-card-title{color:#244C3B;font-weight:850;margin:0 0 10px;font-size:16px}
          .ai-mini-value{margin:0;color:#203528}
          .ai-section-title{font-size:22px;color:#244C3B;margin:4px 0 0;font-weight:850}
          .ai-similarity-list{display:grid;gap:12px}
          .ai-similarity-row{display:flex;justify-content:space-between;align-items:center;gap:14px;background:#fff;border:1px solid #DCE5DC;border-radius:14px;padding:17px 20px;box-shadow:0 3px 12px rgba(36,76,59,.04)}
          .ai-similarity-name{font-weight:800;color:#203528}
          .ai-similarity-badge{border-radius:22px;padding:7px 15px;font-weight:850;font-size:13px;white-space:nowrap}
          .ai-similarity-badge.high{background:#E5EDE2;color:#244C3B}
          .ai-similarity-badge.medium{background:#F3EAD4;color:#765D2D}
          .ai-similarity-badge.low{background:#F4E5E1;color:#965044}
          .ai-similarity-badge.na{background:#ECEFEA;color:#657268}
          .ai-kb-item{background:#244C3B;border:1px solid #789B78;border-radius:17px;padding:23px;margin-top:14px;color:#F7F6EF;box-shadow:0 8px 22px rgba(36,76,59,.10)}
          .ai-kb-title{font-size:21px;color:#fff;margin:4px 0 9px;font-weight:850}
          .ai-kb-subtitle{font-size:17px;color:#9CCFBA;margin:13px 0 5px;font-weight:850}
          .ai-kb-list{padding-left:23px;margin:5px 0 0;display:grid;gap:4px;line-height:1.55}
          .ai-kb-list li::marker{color:#A9C8B1}
          .ai-kb-meta{margin:3px 0;color:#E5EDE2;line-height:1.5}
          .ai-kb-sources{margin-top:5px;padding-top:0}
          .ai-kb-sources ul,.ai-related-list{padding-left:22px;display:grid;gap:8px}\n          .ai-related-sublist{padding-left:22px;margin:4px 0 0;display:grid;gap:4px;list-style:disc}
          .ai-kb-sources li::marker,.ai-related-list li::marker{color:#A9C8B1}
          .ai-kb-sources a,.ai-related-list a{color:#D5E7D8;text-decoration:underline;text-underline-offset:3px;overflow-wrap:anywhere}
          .ai-related-item{padding:8px 0;border-bottom:1px solid rgba(229,237,226,.2)}
          .ai-related-item:last-child{border-bottom:0}
          .ai-related-name{font-weight:850;color:#fff;line-height:1.5}
          .ai-empty-message{color:#E5EDE2}
          @media(max-width:650px){.ai-result-grid{grid-template-columns:1fr}.ai-final-result{padding:19px}.ai-kb-item{padding:17px}.ai-similarity-row{padding:14px}}
        `;
        document.head.appendChild(style);
    }

    function addList(parent, values, className = "ai-kb-list") {
        if (!Array.isArray(values) || !values.length) return;
        const ul = makeElement("ul", className);
        values.forEach(value => {
            if (value !== null && value !== undefined && String(value).trim()) {
                addText(ul, "li", "", value);
            }
        });
        if (ul.children.length) parent.appendChild(ul);
    }

    function addSources(parent, sources, maxCount = Infinity, heading = "") {
        if (!Array.isArray(sources) || !sources.length) return;

        const validUrls = sources.slice(0, maxCount).filter(url => {
            try {
                const parsed = new URL(url);
                return ["http:", "https:"].includes(parsed.protocol);
            } catch (_) {
                return false;
            }
        });
        if (!validUrls.length) return;

        const wrap = makeElement("div", "ai-kb-sources");
        if (heading) addText(wrap, "h5", "ai-kb-subtitle", heading);

        const ul = makeElement("ul", "");
        validUrls.forEach((url, index) => {
            const parsed = new URL(url);
            const li = makeElement("li", "");
            const label = validUrls.length === 1
                ? "Nguồn tham khảo"
                : `Nguồn tham khảo ${index + 1}`;
            const a = makeElement("a", "", label);
            a.href = parsed.href;
            a.target = "_blank";
            a.rel = "noopener noreferrer";
            li.appendChild(a);
            ul.appendChild(li);
        });

        wrap.appendChild(ul);
        parent.appendChild(wrap);
    }

    function similarityLevel(score, modelType = "E5") {
        const value = Number(score);
        if (!Number.isFinite(value)) return { label: "Chưa có dữ liệu", cls: "na" };

        if (modelType === "CLIP") {
            if (value >= 0.60) return { label: "Cao", cls: "high" };
            if (value >= 0.25) return { label: "Trung bình", cls: "medium" };
            return { label: "Thấp", cls: "low" };
        }

        // Giữ nguyên ngưỡng E5 hiện tại.
        if (value >= 0.65) return { label: "Cao", cls: "high" };
        if (value >= 0.40) return { label: "Trung bình", cls: "medium" };
        return { label: "Thấp", cls: "low" };
    }

    function renderFinalPrediction(data) {
        const prediction = data.final_prediction;
        if (!prediction) return null;
        const isFusion = String(data.final_method || "").toLowerCase().includes("fusion");
        const card = makeElement("section", "ai-final-result");
        addText(card, "span", "ai-result-eyebrow", "KẾT QUẢ PHÂN TÍCH");
        const ranked = data.top5 || {};
        const selectedTop5 = isFusion ? ranked.fusion : ranked.resnet50;
        const kb = Array.isArray(data.knowledge_base) ? data.knowledge_base[0] : null;
        const display = mode === "pest"
            ? (kb?.pest_name_vi || kb?.pest_name || prediction.pest_name_vi || prediction.pest_name || selectedTop5?.[0]?.pest_name || "Chưa xác định")
            : (selectedTop5?.[0]?.display_name || kb?.display_name || prediction.display_name || prediction.class_name || "Chưa xác định");
        addText(card, "h3", "ai-final-name", display);
        if (mode === "disease" && kb?.plant_names?.length) addText(card, "p", "ai-final-meta", `Cây trồng: ${kb.plant_names.join(", ")}`);
        addText(card, "p", "ai-final-score-label", isFusion ? "Điểm Fusion" : "Độ tin cậy hiển thị");
        addText(card, "p", "ai-final-score", formatPercent(prediction));
        return card;
    }

    function renderOverview(data) {
        const grid = makeElement("div", "ai-result-grid");
        const modeCard = makeElement("section", "ai-mini-card");
        addText(modeCard, "h3", "ai-mini-title", "Chế độ phân tích");
        addText(
            modeCard,
            "p",
            "ai-mini-value",
            data.analysis_summary?.mode || (data.details?.symptoms_received ? "Ảnh + Văn bản" : "Chỉ hình ảnh")
        );
        grid.appendChild(modeCard);
        return grid;
    }

    function renderSimilarity(data) {
        const section = makeElement("section", "");
        addText(section, "h3", "ai-section-title", "ĐÁNH GIÁ MỨC ĐỘ TƯƠNG ĐỒNG");
        const list = makeElement("div", "ai-similarity-list");
        const clipResults = data.clip_retrieval?.results || [];
        const clipScores = clipResults.map(x => Number(x.best_similarity)).filter(Number.isFinite);
        const clipScore = clipScores.length ? Math.max(...clipScores) : null;
        const e5Score = data.clip_text_comparison?.best_text_similarity;
        const entries = [
            ["CLIP - Ảnh và mô tả", clipScore, "CLIP"],
            ["E5 - Triệu chứng", data.details?.symptoms_received ? e5Score : null, "E5"]
        ];
        entries.forEach(([label, score, modelType]) => {
            const row = makeElement("div", "ai-similarity-row");
            addText(row, "span", "ai-similarity-name", label);
            const level = similarityLevel(score, modelType);
            addText(row, "span", `ai-similarity-badge ${level.cls}`, level.label);
            list.appendChild(row);
        });
        section.appendChild(list);
        return section;
    }

    function renderDiseaseKnowledge(items) {
        if (!Array.isArray(items) || !items.length) return null;

        const wrapper = makeElement("section", "");
        addText(wrapper, "h3", "ai-section-title", "THÔNG TIN BỆNH CÂY TRỒNG");

        const main = items[0];
        const card = makeElement("article", "ai-kb-item");
        addText(card, "h4", "ai-kb-title", main.display_name || main.class_name || "Thông tin bệnh");

        if (main.plant_names?.length || main.plant_parts?.length) {
            addText(card, "h5", "ai-kb-subtitle", "1. Cây trồng và bộ phận bị ảnh hưởng");
            const details = [];
            if (main.plant_names?.length) {
                details.push(`Cây trồng: ${main.plant_names.map(capitalizeFirst).join(", ")}`);
            }
            if (main.plant_parts?.length) {
                details.push(`Bộ phận: ${main.plant_parts.map(capitalizeFirst).join(", ")}`);
            }
            addList(card, details);
        }

        if (main.symptoms?.length) {
            addText(card, "h5", "ai-kb-subtitle", "2. Triệu chứng");
            addList(card, main.symptoms);
        }
        if (main.symptom_groups?.length) {
            addText(card, "h5", "ai-kb-subtitle", "3. Nhóm triệu chứng");
            addList(card, main.symptom_groups);
        }
        if (main.reasons?.length) {
            addText(card, "h5", "ai-kb-subtitle", "4. Nguyên nhân / Thông tin liên quan");
            addList(card, main.reasons);
        }
        addSources(card, main.sources, Infinity, "5. Nguồn tham khảo");
        wrapper.appendChild(card);

        if (items.length > 1) {
            const related = makeElement("section", "ai-kb-item");
            addText(related, "h4", "ai-kb-title", "6. Một số bệnh khác trong kết quả");
            const list = makeElement("ul", "ai-related-list");

            items.slice(1).forEach(item => {
                const li = makeElement("li", "ai-related-item");
                addText(li, "div", "ai-related-name", item.display_name || item.class_name || "Bệnh liên quan");

                const subList = makeElement("ul", "ai-related-sublist");
                if (item.plant_names?.length) {
                    addText(subList, "li", "", `Cây trồng: ${item.plant_names.map(capitalizeFirst).join(", ")}`);
                }
                if (Array.isArray(item.sources) && item.sources.length) {
                    const sourceLi = makeElement("li", "");
                    const sourceWrap = makeElement("div", "ai-kb-sources");
                    const validSources = item.sources.slice(0, 1);
                    validSources.forEach(url => {
                        try {
                            const parsed = new URL(url);
                            if (!["http:", "https:"].includes(parsed.protocol)) return;
                            const a = makeElement("a", "", "Nguồn tham khảo");
                            a.href = parsed.href;
                            a.target = "_blank";
                            a.rel = "noopener noreferrer";
                            sourceWrap.appendChild(a);
                        } catch (_) {}
                    });
                    if (sourceWrap.children.length) {
                        sourceLi.appendChild(sourceWrap);
                        subList.appendChild(sourceLi);
                    }
                }
                if (subList.children.length) li.appendChild(subList);
                list.appendChild(li);
            });

            related.appendChild(list);
            wrapper.appendChild(related);
        }
        return wrapper;
    }

    function renderPestKnowledge(items) {
        if (!Array.isArray(items) || !items.length) return null;
        const wrapper = makeElement("section", "");
        addText(wrapper, "h3", "ai-section-title", "THÔNG TIN SÂU HẠI");
        const main = items[0];
        const card = makeElement("article", "ai-kb-item");
        addText(card, "h4", "ai-kb-title", main.pest_name_vi || main.pest_name || "Chưa có tên sâu hại");
        const sections = [
            ["1. Đặc điểm nhận diện", main.identification],
            ["2. Cách gây hại", main.damage],
            ["3. Triệu chứng gây hại", main.symptoms],
            ["4. Biện pháp phòng ngừa và kiểm soát", main.control]
        ];
        sections.forEach(([title, values]) => {
            if (!Array.isArray(values) || !values.length) return;
            addText(card, "h5", "ai-kb-subtitle", title);
            addList(card, values);
        });
        addSources(card, main.sources, Infinity, "5. Nguồn tham khảo");
        wrapper.appendChild(card);
        if (items.length > 1) {
            const related = makeElement("section", "ai-kb-item");
            addText(related, "h4", "ai-kb-title", "6. Một số loài sâu hại khác có liên quan");
            const list = makeElement("ul", "ai-related-list");
            items.slice(1).forEach(item => {
                const li = makeElement("li", "ai-related-item");
                addText(li, "div", "ai-related-name", item.pest_name_vi || item.pest_name || "Chưa có tên sâu hại");
                addSources(li, item.sources, 1);
                list.appendChild(li);
            });
            related.appendChild(list); wrapper.appendChild(related);
        }
        return wrapper;
    }

    function renderResults(data) {
        if (!resultSection || !resultContent) return;
        injectResultStyles();
        resultContent.replaceChildren();
        const heading = makeElement("div", "ai-result-heading");
        addText(heading, "span", "eyebrow", mode === "disease" ? "BỆNH CÂY TRỒNG" : "IP102 – SÂU HẠI");
        addText(heading, "h2", "", mode === "disease" ? "Kết quả phân tích bệnh cây trồng" : "Kết quả phân tích sâu hại");
        resultContent.appendChild(heading);
        const finalCard = renderFinalPrediction(data);
        if (finalCard) resultContent.appendChild(finalCard);
        resultContent.appendChild(renderOverview(data));
        resultContent.appendChild(renderSimilarity(data));
        const kb = mode === "disease" ? renderDiseaseKnowledge(data.knowledge_base) : renderPestKnowledge(data.knowledge_base);
        if (kb) resultContent.appendChild(kb);
        resultSection.classList.remove("hidden");
        resultSection.scrollIntoView({ behavior: "smooth", block: "start" });
    }

    async function analyzeImage() {
        clearStatus();
        clearPreviousResult();

        if (!selectedImage) {
            showStatus("Vui lòng tải hình ảnh lên trước khi phân tích.", true);
            return;
        }

        const formData = new FormData();
        formData.append("file", selectedImage, selectedImage.name);

        const symptoms = symptomsInput ? symptomsInput.value.trim() : "";
        formData.append("symptoms", symptoms);

        setLoading(true);
        showStatus("Đang gửi ảnh đến máy chủ AI. Quá trình phân tích có thể mất một lúc, đặc biệt khi backend chạy bằng CPU.");

        try {
            const response = await fetch(`${API_BASE_URL}${endpointByMode[mode]}`, {
                method: "POST",
                body: formData
            });

            let data;
            try {
                data = await response.json();
            } catch (_) {
                throw new Error(`Máy chủ trả về dữ liệu không hợp lệ (HTTP ${response.status}).`);
            }

            if (!response.ok) {
                const detail = typeof data.detail === "string"
                    ? data.detail
                    : JSON.stringify(data.detail || data);
                throw new Error(detail || `Yêu cầu thất bại (HTTP ${response.status}).`);
            }

            if (!data.success) {
                throw new Error(data.message || "Phân tích không thành công.");
            }

            showStatus(data.message || "Phân tích hoàn tất.");
            renderResults(data);
        } catch (error) {
            console.error("Nông Trí AI API error:", error);

            let message = error.message || "Không thể kết nối đến máy chủ AI.";
            if (error instanceof TypeError) {
                message = "Không kết nối được backend. Hãy kiểm tra máy chủ AI đang hoạt động và thử tải lại trang.";
            }
            showStatus(`Lỗi: ${message}`, true);
        } finally {
            setLoading(false);
        }
    }

    analyzeButton.addEventListener("click", analyzeImage);

    // Thông báo nhanh tình trạng API khi mở trang.
    fetch(`${API_BASE_URL}/api/health`)
        .then(response => {
            if (!response.ok) throw new Error("Health check failed");
            return response.json();
        })
        .then(data => {
            console.info("Nông Trí AI backend:", data);
        })
        .catch(error => {
            console.warn("Chưa kết nối được backend:", error.message);
        });
})();
