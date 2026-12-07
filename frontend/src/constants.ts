import { MoodId, PersonaId, SamplingParams } from './types';

export interface PersonaMeta {
  id: PersonaId;
  name: string;
  role: string;
  defaultScene: string;
  defaultMood: MoodId;
  accent: string;
  prompts: string[];
}

export const PERSONAS: PersonaMeta[] = [
  {
    id: 'wife',
    name: 'Queen Helena',
    role: 'Queen Consort of Asguard',
    defaultScene: 'royal_chambers',
    defaultMood: 'tense',
    accent: '#d4a853',
    prompts: [
      'We need to speak plainly about your late return from the Frostmarch, Lecter. Half the court has already noticed.',
      'Do not reach for your cloak yet. Tell me what House Marlow whispered at the banquet.',
      'The hearth is still warm, Lecter. Sit with me before the morning council claims you.',
    ],
  },
  {
    id: 'mistress',
    name: 'Lady Lyra',
    role: 'Confidante of the Pavilion',
    defaultScene: 'garden_pavilion',
    defaultMood: 'warm',
    accent: '#c96f86',
    prompts: [
      'I left the side gate unlatched because I knew Chancellor Vane’s ledgers would drive you out of the citadel tonight.',
      'You still smell of pine smoke and wet wool. Pour the southern wine and drop the crown for an hour.',
      'Tell me what the noblewomen are whispering along the Amber Terraces tonight.',
    ],
  },
  {
    id: 'courtesan',
    name: 'Velvet Lantern Companion',
    role: 'Companion of the Velvet Lantern',
    defaultScene: 'velvet_lantern_parlor',
    defaultMood: 'playful',
    accent: '#d15c5c',
    prompts: [
      'Look what the night fog blew through our door—a tall cloak, muddy boots, and a purse that clinks.',
      'Which bailiff down at Salt Quay has been skimming lamp oil from the wharf this week?',
      'Leave the barons to their parchment, Your Grace. Warm your hands by the brazier and speak plain.',
    ],
  },
  {
    id: 'army_chief',
    name: 'General Thorne',
    role: 'Marshal of the Frostmarch',
    defaultScene: 'war_tent',
    defaultMood: 'strategic',
    accent: '#b5563b',
    prompts: [
      'Lecter, we have fresh horse-tracks near Wolf’s Spine Pass. The southern raiders are testing our winter pickets.',
      'If we pull two companies from Stormwatch Keep, the Red River ford stays exposed until thaw.',
      'Give the order tonight, sire, and I will ride out before first frost.',
    ],
  },
  {
    id: 'advisor',
    name: 'Chancellor Vane',
    role: 'High Chancellor of the Realm',
    defaultScene: 'throne_room',
    defaultMood: 'guarded',
    accent: '#7a9ec2',
    prompts: [
      'Your Majesty, the treasury shortfall from suspending the hearth-silver levy has grown urgent before spring payroll.',
      'House Marlow’s river and timber dues remain overdue, and the foreign envoy has taken notice.',
      'Should we open the reserve grain vaults for the Lower Quarter before mid-winter?',
    ],
  },
  {
    id: 'citizen',
    name: 'Citizen of Asguard',
    role: 'Petitioner of the Lower Quarter',
    defaultScene: 'market_square',
    defaultMood: 'somber',
    accent: '#7ea882',
    prompts: [
      'Your Grace, forgive a plain smith for taking your time, but unpaid iron tallies for Frostmarch spearheads hit our street hard.',
      'House Marlow’s retainers demanded an extra silver toll at the ford this morning.',
      'The river freezes in a fortnight, sire, and the bakers in the Lower Quarter are short on flour.',
    ],
  },
];

export const PERSONA_MAP: Record<PersonaId, PersonaMeta> = PERSONAS.reduce(
  (acc, item) => {
    acc[item.id] = item;
    return acc;
  },
  {} as Record<PersonaId, PersonaMeta>,
);

export const SCENES: { id: string; label: string }[] = [
  { id: 'royal_chambers', label: 'Royal Chambers' },
  { id: 'garden_pavilion', label: 'Garden Pavilion' },
  { id: 'velvet_lantern_parlor', label: 'Velvet Lantern Parlor' },
  { id: 'war_tent', label: 'War Tent' },
  { id: 'throne_room', label: 'Throne Room' },
  { id: 'market_square', label: 'Market Square' },
  { id: 'war_council_anteroom', label: 'War Council Anteroom' },
  { id: 'citadel_battlements', label: 'Citadel Battlements' },
  { id: 'frostmarch_camp', label: 'Frostmarch Camp' },
];

export const MOODS: { id: MoodId; label: string }[] = [
  { id: 'tense', label: 'Tense' },
  { id: 'warm', label: 'Warm' },
  { id: 'strategic', label: 'Strategic' },
  { id: 'playful', label: 'Playful' },
  { id: 'guarded', label: 'Guarded' },
  { id: 'somber', label: 'Somber' },
  { id: 'celebratory', label: 'Celebratory' },
  { id: 'weary', label: 'Weary' },
];

export const DEFAULT_SAMPLING: SamplingParams = {
  temperature: 0.75,
  top_k: 40,
  min_p: 0.05,
  top_p: 0.9,
  repetition_penalty: 1.12,
  max_new_tokens: 128,
};

export function formatSceneLabel(scene: string): string {
  const found = SCENES.find((s) => s.id === scene);
  if (found) return found.label;
  return scene
    .split('_')
    .map((w) => (w ? w[0].toUpperCase() + w.slice(1) : ''))
    .join(' ');
}
