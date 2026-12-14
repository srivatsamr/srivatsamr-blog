// get the ninja-keys element
const ninja = document.querySelector('ninja-keys');

// add the home and posts menu items
ninja.data = [{
    id: "nav-about",
    title: "About",
    section: "Navigation",
    handler: () => {
      window.location.href = "/";
    },
  },{id: "nav-blog",
          title: "Blog",
          description: "",
          section: "Navigation",
          handler: () => {
            window.location.href = "/blog/";
          },
        },{id: "nav-cv",
          title: "CV",
          description: "",
          section: "Navigation",
          handler: () => {
            window.location.href = "/cv/";
          },
        },{id: "post-adaptive-pregnancy",
        
          title: "Adaptive Pregnancy",
        
        description: "A scientific approach to making pregnancy decisions",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/pregnancy-decision-flow/";
          
        },
      },{id: "post-i-saw-her",
        
          title: "I SAW Her!",
        
        description: "Reflecting on the pregnancy journey",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/pregnancy-journey/";
          
        },
      },{id: "post-condition-number-intuitive-notes",
        
          title: "Condition Number: Intuitive notes",
        
        description: "",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/condition-number-intuitive-notes/";
          
        },
      },{id: "post-principal-component-analysis-getting-into-representation-learning",
        
          title: "Principal Component Analysis: Getting into Representation Learning",
        
        description: "",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/principal-component-analysis-getting-into-representation-learning/";
          
        },
      },{
        id: 'social-cv',
        title: 'CV',
        section: 'Socials',
        handler: () => {
          window.open("/assets/pdf/SrivatsaMR_CV.pdf", "_blank");
        },
      },{
        id: 'social-instagram',
        title: 'Instagram',
        section: 'Socials',
        handler: () => {
          window.open("https://instagram.com/_measheartist_", "_blank");
        },
      },{
        id: 'social-linkedin',
        title: 'LinkedIn',
        section: 'Socials',
        handler: () => {
          window.open("https://www.linkedin.com/in/srivatsa-mr", "_blank");
        },
      },{
        id: 'social-rss',
        title: 'RSS Feed',
        section: 'Socials',
        handler: () => {
          window.open("/feed.xml", "_blank");
        },
      },{
      id: 'light-theme',
      title: 'Change theme to light',
      description: 'Change the theme of the site to Light',
      section: 'Theme',
      handler: () => {
        setThemeSetting("light");
      },
    },
    {
      id: 'dark-theme',
      title: 'Change theme to dark',
      description: 'Change the theme of the site to Dark',
      section: 'Theme',
      handler: () => {
        setThemeSetting("dark");
      },
    },
    {
      id: 'system-theme',
      title: 'Use system default theme',
      description: 'Change the theme of the site to System Default',
      section: 'Theme',
      handler: () => {
        setThemeSetting("system");
      },
    },];
