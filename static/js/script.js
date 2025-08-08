// MoneyMate - Main JavaScript file

document.addEventListener('DOMContentLoaded', function() {
    // Initialize tooltips
    const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
    tooltipTriggerList.map(function (tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl);
    });

    // Initialize popovers
    const popoverTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="popover"]'));
    popoverTriggerList.map(function (popoverTriggerEl) {
        return new bootstrap.Popover(popoverTriggerEl);
    });

    // Auto-hide alerts after 5 seconds
    setTimeout(function() {
        const alerts = document.querySelectorAll('.alert');
        alerts.forEach(function(alert) {
            const bsAlert = new bootstrap.Alert(alert);
            bsAlert.close();
        });
    }, 5000);
    
    // Handle suggested questions in assistant page
    const suggestedQuestions = document.querySelectorAll('.suggested-question');
    suggestedQuestions.forEach(function(question) {
        question.addEventListener('click', function() {
            const questionText = this.textContent;
            const userInput = document.getElementById('user-input');
            if (userInput) {
                userInput.value = questionText;
                // Submit the form
                const chatForm = document.getElementById('chat-form');
                if (chatForm) {
                    chatForm.submit();
                }
            }
        });
    });
    
    // Handle CSV export button
    const exportCsvBtn = document.getElementById('export-csv-btn');
    if (exportCsvBtn) {
        exportCsvBtn.addEventListener('click', function(e) {
            e.preventDefault();
            const href = this.getAttribute('href');
            // Open in a new tab to avoid any issues with the current page
            window.open(href, '_blank');
        });
    }
});