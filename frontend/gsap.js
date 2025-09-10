/**
 * GSAP Animation Module for Movie Sentiment App
 * Provides smooth animations and transitions
 */

// Import GSAP from CDN
const gsap = window.gsap || window.GSAP;

// Fallback if GSAP is not available
if (!gsap) {
    console.warn('GSAP not available - animations will be disabled');
}

class AnimationController {
    constructor() {
        this.timeline = null;
        this.isInitialized = false;
    }

    /**
     * Initialize animations on page load
     */
    init() {
        if (this.isInitialized) return;
        
        if (!gsap) {
            console.warn('GSAP not available - skipping animations');
            return;
        }
        
        this.setupPageLoadAnimation();
        this.setupThemeToggle();
        this.setupScrollAnimations();
        this.isInitialized = true;
    }

    /**
     * Page load animation sequence
     */
    setupPageLoadAnimation() {
        // Set initial states
        gsap.set('.container', { opacity: 0 });
        gsap.set('header', { y: -50, opacity: 0 });
        gsap.set('.card', { y: 50, opacity: 0, scale: 0.9 });
        gsap.set('.sample-reviews', { y: 30, opacity: 0 });
        gsap.set('footer', { y: 30, opacity: 0 });

        // Create main timeline
        this.timeline = gsap.timeline();

        this.timeline
            .to('.container', { duration: 0.5, opacity: 1 })
            .to('header', { duration: 0.8, y: 0, opacity: 1, ease: "power2.out" }, "-=0.3")
            .to('.card', { duration: 0.8, y: 0, opacity: 1, scale: 1, ease: "back.out(1.7)" }, "-=0.4")
            .to('.sample-reviews', { duration: 0.6, y: 0, opacity: 1, ease: "power2.out" }, "-=0.2")
            .to('footer', { duration: 0.6, y: 0, opacity: 1, ease: "power2.out" }, "-=0.2");
    }

    /**
     * Animate review cards with stagger effect
     */
    animateReviewCards(container) {
        const cards = container.querySelectorAll('.review-card, .sample-card');
        
        gsap.set(cards, { y: 20, opacity: 0 });
        
        gsap.to(cards, {
            duration: 0.6,
            y: 0,
            opacity: 1,
            stagger: 0.08,
            ease: "power2.out"
        });
    }

    /**
     * Animate result display
     */
    animateResult(resultElement, isPositive) {
        gsap.set(resultElement, { scale: 0.8, opacity: 0 });
        
        gsap.to(resultElement, {
            duration: 0.5,
            scale: 1,
            opacity: 1,
            ease: "back.out(1.7)"
        });

        // Animate confidence bar
        const confidenceBar = resultElement.querySelector('.confidence-fill');
        if (confidenceBar) {
            gsap.set(confidenceBar, { width: 0 });
            gsap.to(confidenceBar, {
                duration: 1.2,
                width: confidenceBar.style.width,
                ease: "power2.out"
            });
        }
    }

    /**
     * Animate batch results table
     */
    animateBatchResults(tableBody) {
        const rows = tableBody.querySelectorAll('tr');
        
        gsap.set(rows, { x: -20, opacity: 0 });
        
        gsap.to(rows, {
            duration: 0.4,
            x: 0,
            opacity: 1,
            stagger: 0.05,
            ease: "power2.out"
        });
    }

    /**
     * Animate loading state
     */
    animateLoading(loadingElement) {
        gsap.set(loadingElement, { opacity: 0, scale: 0.9 });
        
        gsap.to(loadingElement, {
            duration: 0.3,
            opacity: 1,
            scale: 1,
            ease: "power2.out"
        });

        // Animate spinner
        const spinner = loadingElement.querySelector('.spinner');
        if (spinner) {
            gsap.to(spinner, {
                duration: 1,
                rotation: 360,
                repeat: -1,
                ease: "none"
            });
        }
    }

    /**
     * Animate error state
     */
    animateError(errorElement) {
        gsap.set(errorElement, { scale: 0.8, opacity: 0 });
        
        gsap.to(errorElement, {
            duration: 0.4,
            scale: 1,
            opacity: 1,
            ease: "back.out(1.7)"
        });

        // Shake animation
        gsap.to(errorElement, {
            duration: 0.1,
            x: -10,
            repeat: 5,
            yoyo: true,
            ease: "power2.inOut"
        });
    }

    /**
     * Animate modal appearance
     */
    animateModal(modalElement) {
        gsap.set(modalElement, { opacity: 0, scale: 0.8 });
        
        gsap.to(modalElement, {
            duration: 0.3,
            opacity: 1,
            scale: 1,
            ease: "back.out(1.7)"
        });
    }

    /**
     * Animate modal close
     */
    animateModalClose(modalElement) {
        gsap.to(modalElement, {
            duration: 0.2,
            opacity: 0,
            scale: 0.8,
            ease: "power2.in",
            onComplete: () => {
                modalElement.style.display = 'none';
            }
        });
    }

    /**
     * Animate chart appearance
     */
    animateChart(canvasElement) {
        gsap.set(canvasElement, { scale: 0.8, opacity: 0 });
        
        gsap.to(canvasElement, {
            duration: 0.6,
            scale: 1,
            opacity: 1,
            ease: "back.out(1.7)"
        });
    }

    /**
     * Animate search results
     */
    animateSearchResults(resultsContainer) {
        const items = resultsContainer.querySelectorAll('.search-result-item');
        
        gsap.set(items, { y: 10, opacity: 0 });
        
        gsap.to(items, {
            duration: 0.3,
            y: 0,
            opacity: 1,
            stagger: 0.05,
            ease: "power2.out"
        });
    }

    /**
     * Animate button click
     */
    animateButtonClick(button) {
        if (!gsap) return;
        
        gsap.to(button, {
            duration: 0.1,
            scale: 0.95,
            yoyo: true,
            repeat: 1,
            ease: "power2.inOut"
        });
    }

    /**
     * Animate form submission
     */
    animateFormSubmission(formElement) {
        gsap.to(formElement, {
            duration: 0.3,
            scale: 0.98,
            ease: "power2.out",
            onComplete: () => {
                gsap.to(formElement, {
                    duration: 0.3,
                    scale: 1,
                    ease: "back.out(1.7)"
                });
            }
        });
    }

    /**
     * Setup theme toggle animation
     */
    setupThemeToggle() {
        const themeToggle = document.getElementById('themeToggle');
        if (themeToggle) {
            themeToggle.addEventListener('click', () => {
                this.animateThemeTransition();
            });
        }
    }

    /**
     * Animate theme transition
     */
    animateThemeTransition() {
        gsap.to('body', {
            duration: 0.5,
            opacity: 0.7,
            ease: "power2.inOut",
            onComplete: () => {
                gsap.to('body', {
                    duration: 0.5,
                    opacity: 1,
                    ease: "power2.inOut"
                });
            }
        });
    }

    /**
     * Setup scroll animations
     */
    setupScrollAnimations() {
        // Animate elements on scroll
        gsap.registerPlugin(ScrollTrigger);
        
        gsap.utils.toArray('.sample-card').forEach((card, index) => {
            gsap.fromTo(card, 
                { y: 50, opacity: 0 },
                {
                    y: 0,
                    opacity: 1,
                    duration: 0.6,
                    ease: "power2.out",
                    scrollTrigger: {
                        trigger: card,
                        start: "top 80%",
                        toggleActions: "play none none reverse"
                    }
                }
            );
        });
    }

    /**
     * Animate success message
     */
    animateSuccessMessage(messageElement) {
        gsap.set(messageElement, { y: -20, opacity: 0 });
        
        gsap.to(messageElement, {
            duration: 0.4,
            y: 0,
            opacity: 1,
            ease: "back.out(1.7)"
        });

        // Auto-hide after 3 seconds
        gsap.to(messageElement, {
            duration: 0.3,
            y: -20,
            opacity: 0,
            ease: "power2.in",
            delay: 3
        });
    }

    /**
     * Animate progress bar
     */
    animateProgressBar(progressElement, percentage) {
        gsap.set(progressElement, { width: 0 });
        
        gsap.to(progressElement, {
            duration: 1.5,
            width: `${percentage}%`,
            ease: "power2.out"
        });
    }

    /**
     * Animate counter numbers
     */
    animateCounter(element, targetValue, duration = 2) {
        gsap.to(element, {
            duration: duration,
            innerText: targetValue,
            ease: "power2.out",
            snap: { innerText: 1 },
            onUpdate: function() {
                element.innerText = Math.ceil(element.innerText);
            }
        });
    }

    /**
     * Animate keyword tags
     */
    animateKeywordTags(container) {
        const tags = container.querySelectorAll('.keyword-tag');
        
        gsap.set(tags, { scale: 0, opacity: 0 });
        
        gsap.to(tags, {
            duration: 0.4,
            scale: 1,
            opacity: 1,
            stagger: 0.1,
            ease: "back.out(1.7)"
        });
    }

    /**
     * Animate movie poster reveal
     */
    animateMoviePoster(posterElement) {
        gsap.set(posterElement, { scale: 0.8, opacity: 0, rotationY: 15 });
        
        gsap.to(posterElement, {
            duration: 0.8,
            scale: 1,
            opacity: 1,
            rotationY: 0,
            ease: "back.out(1.7)"
        });
    }

    /**
     * Animate sentiment meter fill
     */
    animateSentimentMeter(meterElement, percentage) {
        gsap.set(meterElement, { width: 0 });
        
        gsap.to(meterElement, {
            duration: 1.2,
            width: `${percentage}%`,
            ease: "power2.out"
        });
    }

    /**
     * Animate chart data update
     */
    animateChartUpdate(chart, newData) {
        gsap.to(chart, {
            duration: 0.8,
            scale: 1.05,
            ease: "power2.out",
            onComplete: () => {
                // Update chart data here
                gsap.to(chart, {
                    duration: 0.8,
                    scale: 1,
                    ease: "back.out(1.7)"
                });
            }
        });
    }
}

// Create global animation controller instance
window.animationController = new AnimationController();

// Export for module usage
if (typeof module !== 'undefined' && module.exports) {
    module.exports = AnimationController;
}
