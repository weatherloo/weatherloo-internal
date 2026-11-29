/** The Weatherloo team, in the order shown on the About page. Photos live in assets/images/team/. */
export type LinkKind = "website" | "linkedin" | "x" | "github";

export interface TeamLink { kind: LinkKind; label: string; url: string }
export interface Member { name: string; role: "Team Lead" | "Core Member"; program: string; bio: string; photo: number; links: TeamLink[] }

export const TEAM: Member[] = [
  {
    name: "Cindy Li",
    role: "Team Lead",
    program: "4B Computer Science",
    bio:
      "I'm interested in model evals and agentic systems. Previously I interned as an AI Meteorologist at Spire, " +
      "inspiring me to start Weatherloo. Outside of Weatherloo, I enjoy playing chess and piano.",
    photo: require("../../../assets/images/team/cindy.png"),
    links: [
      { kind: "website", label: "cindehaa.com", url: "https://cindehaa.com" },
      { kind: "linkedin", label: "LinkedIn", url: "https://www.linkedin.com/in/cindehaa" },
      { kind: "x", label: "X", url: "https://x.com/cindehaa" },
    ],
  },
  {
    name: "Gabriel Guirguis",
    role: "Team Lead",
    program: "3A Computer Science & Business",
    bio:
      "Interested in software engineering, AI and ML infrastructure. I'm joining Solink to work on agents for " +
      "video surveillance.",
    photo: require("../../../assets/images/team/gabriel.png"),
    links: [{ kind: "linkedin", label: "LinkedIn", url: "https://www.linkedin.com/in/guirguis-gabriel/" }],
  },
  {
    name: "Riza Qin",
    role: "Core Member",
    program: "2A Computing and Financial Management",
    bio:
      "I'm interested in software engineering, AI/ML, and exploring the intersection of technology and finance. " +
      "Previously, I interned at OpenText as a Software Engineer. Outside of Weatherloo, I enjoy playing curling.",
    photo: require("../../../assets/images/team/riza.png"),
    links: [{ kind: "linkedin", label: "LinkedIn", url: "https://www.linkedin.com/in/riza-qin/" }],
  },
  {
    name: "Bhavya Goel",
    role: "Core Member",
    program: "2A Applied Maths with Scientific Computing and Machine Learning",
    bio:
      "I'm interested in product development, software engineering and building solutions using technologies like " +
      "AI/ML. I am currently working at Geosource Energy as a software engineer.",
    photo: require("../../../assets/images/team/bhavya.png"),
    links: [
      { kind: "website", label: "Portfolio", url: "https://bg20061220.github.io/PersonalPortfolio/" },
      { kind: "linkedin", label: "LinkedIn", url: "https://www.linkedin.com/in/bhavya-goel-2616b3285/" },
      { kind: "github", label: "GitHub", url: "https://github.com/bg20061220" },
    ],
  },
];
