import { Image, Linking, Pressable, ScrollView, StyleSheet, Text, View } from "react-native";
import { Link } from "expo-router";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import Svg, { Circle, Path, Rect } from "react-native-svg";
import { Card } from "@/components/Card";
import { SkyBackground } from "@/components/SkyBackground";
import { pageStyle, useWide } from "@/theme/layout";
import { fonts, nightTheme, ThemeContext } from "@/theme/tokens";
import { TEAM, type LinkKind, type Member } from "./members";

const TEAM_MAX_WIDTH = 760; // narrower than the page: the team section sits centred, not full width

/** About the team: one row per member, photo and bio alternating sides. */
export function TeamScreen() {
  const insets = useSafeAreaInsets();
  const wide = useWide();
  return (
    <ThemeContext.Provider value={nightTheme}>
      <View style={s.root}>
        <SkyBackground />
        <ScrollView contentContainerStyle={[s.content, { paddingTop: insets.top + (wide ? 32 : 20), paddingBottom: insets.bottom + 40 }]}>
          <View style={pageStyle(wide)}>
            <View style={s.topBar}>
              <Link href="/" replace asChild>
                <Text style={s.backLink}>‹  Forecast</Text>
              </Link>
            </View>
            <View style={s.column}>
              <Text style={s.title}>About the team</Text>
              <Text style={s.subtitle}>The University of Waterloo students building Weatherloo.</Text>
              {TEAM.map((m, i) => <MemberRow key={m.name} member={m} photoRight={i % 2 === 0} wide={wide} />)}
            </View>
          </View>
        </ScrollView>
      </View>
    </ThemeContext.Provider>
  );
}

function MemberRow({ member, photoRight, wide }: { member: Member; photoRight: boolean; wide: boolean }) {
  const size = wide ? 168 : 96;
  return (
    <Card>
      <View style={[s.row, photoRight && s.rowReverse, { gap: wide ? 28 : 16 }]}>
        <Image
          source={member.photo}
          accessibilityLabel={`Photo of ${member.name}`}
          resizeMode="cover"
          style={{ width: size, height: size, borderRadius: size / 2 }}
        />
        <View style={s.bio}>
          <View style={s.nameRow}>
            <Text style={[s.name, !wide && s.nameNarrow]}>{member.name}</Text>
            <Text style={[s.role, member.role === "Team Lead" && s.roleLead]}>{member.role}</Text>
          </View>
          <Text style={s.program}>{member.program}</Text>
          <Text style={s.text}>{member.bio}</Text>
          <View style={s.links}>
            {member.links.map((l) => (
              <Pressable
                key={l.url}
                accessibilityRole="link"
                accessibilityLabel={`${member.name} on ${l.label}`}
                onPress={() => Linking.openURL(l.url)}
                style={({ hovered, pressed }: { hovered?: boolean; pressed: boolean }) => [
                  s.link, (hovered || pressed) && s.linkActive,
                ]}
              >
                <LinkIcon kind={l.kind} />
                <Text style={s.linkText}>{l.label}</Text>
              </Pressable>
            ))}
          </View>
        </View>
      </View>
    </Card>
  );
}

/** Small monochrome glyphs: globe for a website, the LinkedIn, GitHub and X marks for profiles. */
function LinkIcon({ kind, size = 16, color = "#fff" }: { kind: LinkKind; size?: number; color?: string }) {
  return (
    <Svg width={size} height={size} viewBox="0 0 24 24">
      {kind === "website" && (
        <>
          <Circle cx="12" cy="12" r="9" stroke={color} strokeWidth={1.8} fill="none" />
          <Path d="M3 12h18M12 3c2.6 2.8 3.9 5.8 3.9 9s-1.3 6.2-3.9 9c-2.6-2.8-3.9-5.8-3.9-9S9.4 5.8 12 3z"
            stroke={color} strokeWidth={1.6} fill="none" />
        </>
      )}
      {kind === "linkedin" && (
        <>
          <Rect x="2.5" y="2.5" width="19" height="19" rx="3.5" fill={color} />
          <Path d="M7 10v7M7 7v.01M11 17v-7M11 13.2c0-2 1.2-3.2 2.8-3.2 1.6 0 2.7 1 2.7 3.2V17"
            stroke="#1b2252" strokeWidth={2} strokeLinecap="round" fill="none" />
        </>
      )}
      {kind === "github" && (
        <Path
          fill={color}
          d="M12 2.5a9.5 9.5 0 0 0-3 18.52c.48.09.65-.2.65-.46v-1.6c-2.64.57-3.2-1.27-3.2-1.27-.43-1.1-1.06-1.39-1.06-1.39-.86-.59.07-.58.07-.58.95.07 1.45.98 1.45.98.85 1.45 2.22 1.03 2.76.79.09-.61.33-1.03.6-1.27-2.11-.24-4.33-1.06-4.33-4.69 0-1.04.37-1.89.98-2.55-.1-.24-.42-1.21.09-2.52 0 0 .8-.26 2.61.97a9.1 9.1 0 0 1 4.76 0c1.81-1.23 2.61-.97 2.61-.97.51 1.31.19 2.28.09 2.52.61.66.98 1.51.98 2.55 0 3.64-2.22 4.45-4.34 4.68.34.3.65.88.65 1.77v2.63c0 .26.17.56.66.46A9.5 9.5 0 0 0 12 2.5z"
        />
      )}
      {kind === "x" && (
        <Path d="M4 4l16 16M20 4L4 20" stroke={color} strokeWidth={2.2} strokeLinecap="round" />
      )}
    </Svg>
  );
}

const s = StyleSheet.create({
  root: { flex: 1 },
  content: { alignItems: "center" },
  topBar: { flexDirection: "row", justifyContent: "space-between", alignItems: "center" },
  backLink: { color: "#fff", fontFamily: fonts.medium, fontSize: 14, paddingVertical: 6 },
  column: { width: "100%", maxWidth: TEAM_MAX_WIDTH, alignSelf: "center", gap: 14 },
  title: { color: "#fff", fontFamily: fonts.semi, fontSize: 34, letterSpacing: -0.5, marginTop: 4 },
  subtitle: { color: "rgba(225,228,255,0.72)", fontFamily: fonts.regular, fontSize: 15, lineHeight: 21, marginTop: -6, marginBottom: 4 },
  row: { flexDirection: "row", alignItems: "center" },
  rowReverse: { flexDirection: "row-reverse" },
  bio: { flex: 1, gap: 4 },
  nameRow: { flexDirection: "row", alignItems: "center", flexWrap: "wrap", gap: 8 },
  name: { color: "#fff", fontFamily: fonts.semi, fontSize: 22 },
  role: {
    color: "#fff", fontFamily: fonts.semi, fontSize: 11, letterSpacing: 0.4, textTransform: "uppercase",
    paddingVertical: 3, paddingHorizontal: 8, borderRadius: 999, overflow: "hidden",
    backgroundColor: "rgba(255,255,255,0.14)",
  },
  roleLead: { color: "#1b1406", backgroundColor: "#ffd43b" },
  nameNarrow: { fontSize: 19 },
  program: { color: "rgba(225,228,255,0.72)", fontFamily: fonts.medium, fontSize: 13, marginBottom: 6 },
  text: { color: "#fff", fontFamily: fonts.regular, fontSize: 15, lineHeight: 22 },
  links: { flexDirection: "row", flexWrap: "wrap", gap: 8, marginTop: 10 },
  link: {
    flexDirection: "row", alignItems: "center", gap: 6, paddingVertical: 5, paddingHorizontal: 10,
    borderRadius: 999, backgroundColor: "rgba(255,255,255,0.12)",
  },
  linkActive: { backgroundColor: "rgba(255,255,255,0.24)" },
  linkText: { color: "#fff", fontFamily: fonts.medium, fontSize: 13 },
});
